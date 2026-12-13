"""Aprender de un error concreto: te equivocaste, esto era, y que lo recuerde.

    python -m gravity corregir "¿quién eres?" \\
        --mal "soy un caballero andante" --bien "soy Gravity, un modelo local"

Qué hace, en orden:

1. Apunta el error en `weights/errores.jsonl` con la pregunta, la respuesta mala
   y la buena. Ese fichero es el registro de fallos: se puede leer y contar.
2. Escribe la corrección como un par de conversación en `data/chat/correcciones.txt`,
   que es texto de entrenamiento como cualquier otro.
3. Con `--aplicar`, la entrena **con el freno de siempre** (`aprender`): si no
   mejora en lo nuevo o estropea lo viejo, los pesos no se tocan y se dice.

Detalle que importa: **no se entrena con la respuesta mala**. Entrenar con lo
que estuvo mal enseña a repetirlo; lo que se aprende es la corrección. El error
se guarda para poder mirarlo, no para meterlo en el gradiente.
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
    """Guarda el error y escribe la corrección. Devuelve el registro escrito."""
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
    ap = argparse.ArgumentParser(prog="gravity corregir", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pregunta", help="lo que le dijiste")
    ap.add_argument("--mal", default="", help="lo que contestó (lo que estuvo mal)")
    ap.add_argument("--bien", required=True, help="lo que debería haber contestado")
    ap.add_argument("--aplicar", action="store_true",
                    help="entrenarlo ahora, con el examen de siempre")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-4,
                    help="suave a propósito: una corrección no debe reescribir el modelo")
    ap.add_argument("--ratio", type=float, default=0.2, help="peso del material nuevo")
    ap.add_argument("--solo-ultima-capa", dest="solo_ultima", action="store_true",
                    help="entrena solo la última capa: la respuesta cambia antes y olvida menos")
    ap.add_argument("--weights", default=None)
    args = ap.parse_args(argv)

    registro = apuntar(args.pregunta, args.mal, args.bien)
    print(f"apuntado: «{registro['pregunta']}» -> «{registro['bien']}»")
    print(f"  registro: {ERRORES}")

    if not args.aplicar:
        print("  (sin --aplicar: queda escrito y se usará en la próxima pasada de `learn`)")
        return 0

    from .data import read_bytes
    from .io import load, save
    from .learn import aprender

    ruta = str(resolve_weights(args.weights))
    params, cfg, meta = load(ruta)
    texto = read_bytes(CORRECCIONES)
    # repetir hasta el mínimo que pide aprender(); si no, no hay examen posible
    while len(texto) < 4096:
        texto = texto + b"\n" + texto
    replay = read_bytes("data/mixto") or read_bytes("data/seed") or b""

    from .learn import ultima_capa

    params, cfg, veredicto = aprender(params, cfg, texto, replay, steps=args.steps,
                                      lr=args.lr, ratio=args.ratio, tolerance=0.05,
                                      entrenables=ultima_capa(params, cfg) if args.solo_ultima else None)
    print(f"examen: nuevo {veredicto['before']['new_bpb']:.3f} -> {veredicto['after']['new_bpb']:.3f} bpb | "
          f"repaso {veredicto['before']['replay_bpb']:.3f} -> {veredicto['after']['replay_bpb']:.3f} bpb")
    if veredicto["accepted"]:
        save(ruta, params, cfg, meta={**{k: v for k, v in meta.items() if k != "cfg"},
                                      "correcciones": int(meta.get("correcciones", 0)) + 1})
        print(f"guardado en {ruta}")
    else:
        print("rechazado: los pesos no se tocan (no mejoraba lo suficiente o estropeaba el repaso)")
    return 0 if veredicto["accepted"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
