"""Multiple-choice exam: does it know, reason and converse, or just write nicely?

    python scripts/examen.py --weights weights/gravity.npz
    python scripts/examen.py --weights a.npz b.npz --answers

Each question in `data/examen/eleccion.json` has a right answer and a wrong
one of nearly identical form ("es París" / "es Roma"). The winner is whichever
costs the model fewer bits after the question; chance is 50 %. It measures
what bits/byte cannot see: whether the model tells true from false.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from gravity import model as M  # noqa: E402
from gravity.cuant import tipo_pedido  # noqa: E402
from gravity.io import load  # noqa: E402
from gravity.sample import BOT_MARK, USER_MARK  # noqa: E402
from gravity.tokenizer import encode  # noqa: E402

EXAMEN = RAIZ / "data" / "examen" / "eleccion.json"


def bits(params, cfg, prefijo: str, respuesta: str) -> float:
    """Total bits of `respuesta` given `prefijo` (only its own bytes count)."""
    pre = [int(i) for i in encode(prefijo)]
    resp = [int(i) for i in encode(respuesta)]
    seq = (pre + resp)[-(cfg["ctx"] + 1):]
    x, y = np.array([seq[:-1]]), np.array([seq[1:]])
    y[:, : len(seq) - 1 - len(resp)] = -1
    loss, _, _ = M.forward(params, cfg, x, y)
    return float(loss) * len(resp) / math.log(2)


def examinar(params, cfg, preguntas) -> dict:
    aciertos = defaultdict(list)

    for p in preguntas:
        prefijo = f"{USER_MARK} {p['pregunta']}\n{BOT_MARK} "
        bien = bits(params, cfg, prefijo, p["bien"] + "\n")
        mal = bits(params, cfg, prefijo, p["mal"] + "\n")
        aciertos[p["tipo"]].append(bien < mal)

    total = [a for lista in aciertos.values() for a in lista]
    return {"total": sum(total) / len(total), **{t: sum(v) / len(v) for t, v in aciertos.items()}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", nargs="+", default=[str(RAIZ / "weights" / "gravity.npz")])
    ap.add_argument("--answers", dest="respuestas", action="store_true",
                    help="show what it answers for one question of each type")
    args = ap.parse_args(argv)
    preguntas = json.loads(EXAMEN.read_text(encoding="utf-8"))

    for w in args.weights:
        params, cfg, _ = load(w, cuant=tipo_pedido())
        r = examinar(params, cfg, preguntas)
        detalle = "  ".join(f"{t} {v:.0%}" for t, v in r.items() if t != "total")
        print(f"{Path(w).name}: {r['total']:.0%} de {len(preguntas)}  ({detalle})")

        if args.respuestas:
            vistos = set()

            for p in preguntas:
                if p["tipo"] in vistos:
                    continue

                vistos.add(p["tipo"])
                ids = np.array([[int(i)
                                 for i in encode(f"{USER_MARK} {p['pregunta']}\n{BOT_MARK} ")]])
                out = M.sample(params, cfg, ids, 120, temperature=0.3, top_k=20, seed=0)
                texto = bytes(int(i) for i in out[0, ids.shape[1]:]).decode("utf-8", "replace")
                print(f"  {p['pregunta']}\n    -> {texto.split(chr(10))[0]}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
