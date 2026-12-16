"""Learn from a specific mistake: the model was wrong, here is the right answer, remember it.

    python -m gravity fix "¿quién eres?" \\
        --wrong "soy un caballero andante" --right "soy Gravity, un modelo local"

What it does, in order:

1. Logs the mistake to `weights/errores.jsonl` with the question, the wrong answer
   and the right one. That file is the failure log: it can be read and counted.
2. Writes the correction as a conversation pair to `data/chat/correcciones.txt`,
   which is training text like any other.
3. With `--apply`, trains on it **behind the usual guard** (`aprender`): if it
   does not improve on the new text or degrades the old, the weights are left
   untouched and this is reported.

Key detail: **the wrong answer is never trained on**. Training on what was wrong
teaches the model to repeat it; what is learned is the correction. The mistake is
kept for inspection, not fed into the gradient.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .io import resolve_weights

ERRORES = Path("weights/errores.jsonl")
CORRECCIONES = Path("data/chat/correcciones.txt")
MARCA = "## correcciones del usuario\n"


def _par(pregunta: str, buena: str) -> str:
    return f"<usuario> {pregunta.strip()}\n<gravity> {buena.strip()}\n"


def apuntar(pregunta: str, mala: str, buena: str, errores: Path = ERRORES,
            correcciones: Path = CORRECCIONES) -> dict:
    """Log the mistake and write the correction. Returns the written record."""
    for etiqueta, texto in (("pregunta", pregunta), ("buena", buena)):
        if not texto or not texto.strip():
            raise SystemExit(f"falta la {etiqueta}")

    if pregunta.strip().lower() == buena.strip().lower():
        raise SystemExit("la corrección es igual a la pregunta: no hay nada que aprender")

    registro = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "pregunta": pregunta.strip(),
        "mal": (mala or "").strip(),
        "bien": buena.strip(),
    }
    errores.parent.mkdir(parents=True, exist_ok=True)

    with errores.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(registro, ensure_ascii=False) + "\n")

    correcciones.parent.mkdir(parents=True, exist_ok=True)
    nuevo = not correcciones.exists()

    with correcciones.open("a", encoding="utf-8") as fh:
        if nuevo:
            fh.write(MARCA)

        fh.write(_par(pregunta, buena))

    return registro


def main(argv=None):
    ap = argparse.ArgumentParser(prog="gravity fix", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pregunta", help="what was said to the model")
    ap.add_argument("--wrong", dest="mal", default="", help="what it replied (the wrong answer)")
    ap.add_argument("--right", dest="bien", required=True, help="what it should have replied")
    ap.add_argument("--apply", dest="aplicar", action="store_true",
                    help="train on it now, with the usual exam")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-4,
                    help="deliberately low: a correction must not rewrite the model")
    ap.add_argument("--ratio", type=float, default=0.2, help="weight of the new material")
    ap.add_argument("--last-layer-only", dest="solo_ultima", action="store_true",
                    help="train only the last layer: the answer changes sooner and less is "
                         "forgotten")
    ap.add_argument("--weights", default=None)
    args = ap.parse_args(argv)
    registro = apuntar(args.pregunta, args.mal, args.bien)

    print(f"apuntado: «{registro['pregunta']}» -> «{registro['bien']}»")
    print(f"  registro: {ERRORES}")

    if not args.aplicar:
        print("  (sin --apply: queda escrito y se usará en la próxima pasada de `learn`)")
        return 0

    from .data import read_bytes
    from .io import load, save
    from .learn import aprender

    ruta = str(resolve_weights(args.weights))
    params, cfg, meta = load(ruta)
    texto = read_bytes(CORRECCIONES)

    # repeat up to the minimum aprender() requires; otherwise no exam is possible
    while len(texto) < 4096:
        texto = texto + b"\n" + texto

    replay = read_bytes("data/mixto") or read_bytes("data/seed") or b""

    from .learn import ultima_capa

    params, cfg, veredicto = aprender(
        params, cfg, texto, replay, steps=args.steps, lr=args.lr, ratio=args.ratio,
        tolerance=0.05, entrenables=ultima_capa(params, cfg) if args.solo_ultima else None)
    print(f"examen: nuevo {veredicto['before']['new_bpb']:.3f} -> "
          f"{veredicto['after']['new_bpb']:.3f} bpb | "
          f"repaso {veredicto['before']['replay_bpb']:.3f} -> "
          f"{veredicto['after']['replay_bpb']:.3f} bpb")

    if veredicto["accepted"]:
        save(ruta, params, cfg, meta={**{k: v for k, v in meta.items() if k != "cfg"},
                                      "correcciones": int(meta.get("correcciones", 0)) + 1})
        print(f"guardado en {ruta}")
    else:
        print("rechazado: los pesos no se tocan (no mejoraba lo suficiente o estropeaba el repaso)")

    return 0 if veredicto["accepted"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
