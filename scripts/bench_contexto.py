"""Benchmark de contexto: compara checkpoints en lo que importa al alargar el contexto.

    python scripts/bench_contexto.py weights/a.npz weights/b.npz ...
    python scripts/bench_contexto.py weights/*.npz --json resultados.json

Todo se mide con la cola de validación de `data/mixto` (los últimos 64 kB, que
ningún modelo vio al entrenar) y leyendo byte a byte con el estado recurrente,
que es como genera Gravity de verdad:

1. bpb-128   nota de siempre, en ventanas de 128 bytes.
2. distancia nota según lo lejos que va leyendo (1-127, 128-511, 512-1023,
             1024-2047): ¿empeora pasado su contexto de entrenamiento?
3. copia     un trozo de 48 bytes, relleno y el mismo trozo otra vez. Si el
             modelo usa lo que leyó, la segunda copia le cuesta menos bits.
4. chat      bits de las respuestas de los diálogos de data/chat dada la pregunta.
5. velocidad bytes por segundo generando 200 bytes, y parámetros que cuentan.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gravity import model as M  # noqa: E402
from gravity.data import Corpus, read_bytes  # noqa: E402
from gravity.eval import bpb  # noqa: E402
from gravity.io import load  # noqa: E402
from gravity.sample import BOT_MARK, USER_MARK  # noqa: E402

TRAMOS = [(1, 128), (128, 512), (512, 1024), (1024, 2048)]
DISTANCIAS = [64, 400, 1500]


def bits_por_byte(params, cfg, seq: np.ndarray) -> np.ndarray:
    """-log2 p(seq[i+1] | seq[:i+1]) para cada i, leyendo con el estado recurrente."""
    estado = M.init_state(cfg)
    bits = np.empty(len(seq) - 1, np.float64)
    for i in range(len(seq) - 1):
        logits = np.asarray(M.forward_step(params, cfg, np.asarray([seq[i]]), estado))[0]
        logits = logits - logits.max()
        logp = logits[seq[i + 1]] - np.log(np.exp(logits).sum())
        bits[i] = -logp / np.log(2.0)
    return bits


def medir(ruta: str, val: np.ndarray, pares: list[tuple[str, str]], muestras: int) -> dict:
    params, cfg, meta = load(ruta)
    sin_pos = bool(cfg.get("nope"))
    r: dict = {"pesos": Path(ruta).name, "sin_posiciones": sin_pos, "ctx_entreno": cfg["ctx"]}
    r["parametros"] = M.n_params(cfg) - (cfg["ctx"] * cfg["d_model"] if sin_pos else 0)

    # 1. la nota de siempre, a 128
    r["bpb_128"] = bpb(params, dict(cfg, ctx=128), val, n_windows=16)

    # 2. por distancia: varias lecturas largas repartidas por la validación
    paso = (len(val) - 2049) // muestras
    tramos = {f"{a}-{b - 1}": [] for a, b in TRAMOS}
    for k in range(muestras):
        bits = bits_por_byte(params, cfg, val[k * paso: k * paso + 2049])
        for a, b in TRAMOS:
            tramos[f"{a}-{b - 1}"].append(bits[a - 1:b - 1].mean())
    r["bpb_por_distancia"] = {t: float(np.mean(v)) for t, v in tramos.items()}

    # 3. copia: el mismo trozo dos veces, con relleno entre medias
    rng = np.random.default_rng(0)
    r["copia"] = {}
    for d in DISTANCIAS:
        primera, segunda = [], []
        for _ in range(muestras):
            a = int(rng.integers(0, len(val) - 48))
            b = int(rng.integers(0, len(val) - d))
            trozo = val[a:a + 48]
            seq = np.concatenate([trozo, val[b:b + d], trozo])
            bits = bits_por_byte(params, cfg, seq)
            primera.append(bits[1:47].mean())          # dentro de la 1.ª copia
            segunda.append(bits[48 + d:48 + d + 47].mean())  # dentro de la 2.ª
        r["copia"][str(d)] = {"primera": float(np.mean(primera)),
                              "segunda": float(np.mean(segunda))}

    # 4. chat: cuánto le cuestan las respuestas sabiendo la pregunta
    bits_chat, n = 0.0, 0
    for pregunta, respuesta in pares:
        prefijo = f"{USER_MARK} {pregunta}\n{BOT_MARK} ".encode()
        seq = np.frombuffer(prefijo + respuesta.encode() + b"\n", np.uint8)
        bits = bits_por_byte(params, cfg, seq)
        bits_chat += bits[len(prefijo) - 1:].sum()
        n += len(seq) - len(prefijo)
    r["chat_bpb"] = bits_chat / n

    # 5. velocidad generando
    ids = np.frombuffer(f"{USER_MARK} hola\n{BOT_MARK} ".encode(), np.uint8).reshape(1, -1)
    t0 = time.perf_counter()
    for _ in M.sample_stream(params, cfg, ids.astype(np.int64), 200, 0.7, 40, 0):
        pass
    r["bytes_por_segundo"] = 200 / (time.perf_counter() - t0)
    return r


def pares_de_chat(limite: int) -> list[tuple[str, str]]:
    texto = read_bytes(["data/chat"]).decode("utf-8", "ignore")
    pares, pregunta = [], None
    for linea in texto.splitlines():
        if linea.startswith(USER_MARK):
            pregunta = linea[len(USER_MARK):].strip()
        elif linea.startswith(BOT_MARK) and pregunta:
            pares.append((pregunta, linea[len(BOT_MARK):].strip()))
            pregunta = None
    vistos, unicos = set(), []
    for p in pares:  # data/chat repite los pares con el orden rotado
        if p not in vistos:
            vistos.add(p)
            unicos.append(p)
    return unicos[:limite]


def tabla(resultados: list[dict]) -> str:
    filas = [("", [r["pesos"] for r in resultados])]
    filas.append(("parámetros", [f"{r['parametros']:,}".replace(",", ".") for r in resultados]))
    filas.append(("bpb a 128", [f"{r['bpb_128']:.3f}" for r in resultados]))
    for t in resultados[0]["bpb_por_distancia"]:
        filas.append((f"bpb bytes {t}", [f"{r['bpb_por_distancia'][t]:.3f}" for r in resultados]))
    for d in resultados[0]["copia"]:
        filas.append((f"copia a {d}: 1.ª → 2.ª",
                      [f"{r['copia'][d]['primera']:.2f} → {r['copia'][d]['segunda']:.2f}"
                       for r in resultados]))
    filas.append(("chat (bpb respuestas)", [f"{r['chat_bpb']:.3f}" for r in resultados]))
    filas.append(("bytes/s generando", [f"{r['bytes_por_segundo']:.0f}" for r in resultados]))
    ancho = max(len(f) for f, _ in filas)
    col = max(len(c) for _, cs in filas for c in cs)
    return "\n".join(f"{f:<{ancho}}  " + "  ".join(f"{c:>{col}}" for c in cs) for f, cs in filas)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="benchmark de contexto entre checkpoints")
    ap.add_argument("pesos", nargs="+")
    ap.add_argument("--muestras", type=int, default=6, help="lecturas por prueba")
    ap.add_argument("--pares", type=int, default=40, help="diálogos de data/chat")
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)

    val = Corpus(read_bytes(["data/mixto"])).val
    pares = pares_de_chat(args.pares)
    resultados = []
    for ruta in args.pesos:
        t0 = time.time()
        resultados.append(medir(ruta, val, pares, args.muestras))
        print(f"· {Path(ruta).name} medido en {time.time() - t0:.0f} s", flush=True)
    print()
    print(tabla(resultados))
    if args.json:
        Path(args.json).write_text(json.dumps(resultados, indent=2, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
