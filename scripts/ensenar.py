"""Teach Gravity the lessons in data/lecciones with /learn, asking before and after.

    python scripts/ensenar.py --weights weights/gravity-05b.npz --quick   # checks it all runs
    python scripts/ensenar.py --weights weights/gravity-05b.npz           # the whole run

It talks through Gravity's own REPL session: three questions per lesson (two taught
wordings, plain and formal, and one never taught), then `/learn data/lecciones --steps N`
(again with half and then a quarter of the steps if the forgetting guard rejects it),
`/save` to a copy (the original file is never written), and the same questions to that
copy as saved. The JSON report next to the copy is rewritten after every phase, so a
crash or a disconnect keeps what was done.

The 0.5B needs an NVIDIA GPU with CuPy and at least 16 GB (`pip install cupy-cuda12x`;
Colab has it); under 20 GB it learns in batches of 4 instead of 8.
"""

from __future__ import annotations

import argparse
import difflib
import io
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

# GRAVITY_HOME is a fresh temp dir: answers must come from the weights, not stored memory.
RAIZ = Path(__file__).resolve().parent.parent
os.environ.setdefault("GRAVITY_BACKEND", "cupy")
os.environ["GRAVITY_HOME"] = tempfile.mkdtemp(prefix="gravity-lecciones-")
sys.path.insert(0, str(RAIZ))

from gravity import model as M  # noqa: E402
from gravity.backend import describe_backend, is_gpu, xp  # noqa: E402
from gravity.data import read_bytes, to_array  # noqa: E402
from gravity.eval import bpb  # noqa: E402
from gravity.evolve import score_reply  # noqa: E402
from gravity.repl import Sesion, parece_pregunta  # noqa: E402
from gravity.sample import BOT_MARK, USER_MARK  # noqa: E402
from gravity.tokenizer import encode  # noqa: E402

LECCIONES = "data/lecciones"
TIPOS = ("taught", "formal", "new")
GRANDE = 50_000_000


class Eco(io.StringIO):
    """What the session says during /learn: shown live and kept for the report."""

    def write(self, texto):
        sys.stdout.write(texto)
        return super().write(texto)


def bits(s, pregunta, respuesta):
    """Bits per byte Gravity needs for the right answer after the question (lower = knows it)."""
    pre = [int(i) for i in encode(f"{USER_MARK} {pregunta}\n{BOT_MARK} ")]
    resp = [int(i) for i in encode(f"{respuesta}\n\n{USER_MARK}")]
    return -score_reply(s.params, s.cfg, pre, resp) / math.log(2)


def examinar(s, temas, fase):
    """Each question in a fresh conversation, as a user would ask it."""
    filas = []
    total = sum(len(t["conceptos"]) for t in temas) * len(TIPOS)
    s.out = io.StringIO()

    for tema in temas:
        for c in tema["conceptos"]:
            for tipo, q in zip(TIPOS, (*c["preguntas"][:2], c["pregunta_prueba"])):
                s.memoria, s._esperando, s._ultima_pregunta = [], "", ""
                r = s.preguntar(q).strip()
                filas.append({
                    "id": c["id"], "type": tipo, "question": q, "answer": r,
                    "right_answer": c["respuesta"], "bpb": bits(s, q, c["respuesta"]),
                    "similarity": difflib.SequenceMatcher(
                        None, r.lower(), c["respuesta"].lower()).ratio(),
                    "asked_as_question": parece_pregunta(q),
                })
                print(f"[{fase} {len(filas)}/{total}] you: {q}\ngravity: {r}\n", flush=True)

    return filas


def resumen(filas):
    """Per question type. «no lo sé» can only replace answers to what the REPL takes as a
    question (the rest are generated aloud), so it is counted against those."""
    out = {}

    for tipo in TIPOS:
        f = [x for x in filas if x["type"] == tipo]
        out[tipo] = {
            "questions": len(f),
            "bpb": round(sum(x["bpb"] for x in f) / len(f), 3),
            "nearly_identical": sum(x["similarity"] >= 0.8 for x in f),
            "asked_as_question": sum(x["asked_as_question"] for x in f),
            "dont_know": sum(x["answer"].startswith("no lo sé") for x in f),
        }

    return out


def lote(s):
    """/learn batch that fits: on the 0.5B about 17 GiB at 8 and 13 GiB at 4 (estimated)."""
    if M.n_params(s.cfg) < GRANDE:
        return 8

    if not is_gpu():
        raise SystemExit("this model needs an NVIDIA GPU with CuPy (pip install cupy-cuda12x): "
                         "on the CPU it would take days")

    memoria = xp.cuda.Device().mem_info[1]

    if memoria < 15e9:
        raise SystemExit(f"this GPU has {memoria / 1e9:.0f} GB; the 0.5B needs at least 16 GB")

    return 8 if memoria >= 20e9 else 4


def guardar(ruta, informe, t0):
    """Rewrite the report: after a crash or a disconnect it still holds what was done."""
    informe["minutes"] = round((time.time() - t0) / 60, 1)
    ruta.write_text(json.dumps(informe, ensure_ascii=False, indent=1), encoding="utf-8")


def texto_fase(fase, r):
    return (f"{fase} {r['bpb']:.3f} bpb, {r['nearly_identical']}/{r['questions']} right, "
            f"{r['dont_know']}/{r['asked_as_question']} «no lo sé»")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", default=None,
                    help="the copy /save writes (default: <weights>-learned.npz, or "
                         "-quick.npz with --quick); the report goes next to it as .json")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--quick", action="store_true",
                    help="one lesson per topic and 2 steps: checks that everything runs")
    args = ap.parse_args(argv)
    pesos = Path(args.weights).resolve()
    sufijo = "-quick.npz" if args.quick else "-learned.npz"
    copia = Path(args.out).resolve() if args.out else pesos.with_name(pesos.stem + sufijo)
    ruta = copia.with_suffix(".json")
    pasos = 2 if args.quick else args.steps

    if copia == pesos:
        raise SystemExit("--out must not be the --weights file: the original is never written")

    copia.parent.mkdir(parents=True, exist_ok=True)
    os.chdir(RAIZ)  # /learn reads its replay from data/mixto
    temas = json.loads(Path(LECCIONES, "preguntas.json").read_text(encoding="utf-8"))

    if args.quick:
        temas = [{**t, "conceptos": t["conceptos"][:1]} for t in temas]

    t0 = time.time()
    s = Sesion(weights=str(pesos), out=io.StringIO(), auto=False, plano=True, stats=False,
               seed=0)
    n = lote(s)
    repaso = to_array(read_bytes("data/mixto"))
    print(f"{pesos.name}: {M.n_params(s.cfg):,} params | {describe_backend()} | batch {n}",
          flush=True)
    informe = {"weights": str(pesos), "copy": None, "backend": describe_backend(), "batch": n,
               "review_bpb": {"before": bpb(s.params, s.cfg, repaso, n_windows=4)},
               "learn": [], "before": None, "after": None, "minutes": None,
               "answers_before": None, "answers_after": None}
    antes = examinar(s, temas, "before")
    informe.update(before=resumen(antes), answers_before=antes)
    guardar(ruta, informe, t0)

    for k in (pasos, pasos // 2, pasos // 4):
        if k < 1 or s.pendiente:
            break

        s.out = eco = Eco()
        t1 = time.time()
        print(f"you: /learn {LECCIONES} --steps {k} --batch {n}", flush=True)
        s.linea(f"/learn {LECCIONES} --steps {k} --batch {n}")
        informe["learn"].append({"steps": k, "accepted": s.pendiente, "said": eco.getvalue(),
                                 "minutes": round((time.time() - t1) / 60, 1)})
        guardar(ruta, informe, t0)

    if s.pendiente:
        s.weights = str(copia)  # /save writes the copy; the original stays as it was
        s.linea("/save")
        s._cargar()  # from here on it answers from the file /save wrote (int8), not from RAM
        despues = examinar(s, temas, "after")
        informe.update(copy=str(copia), after=resumen(despues), answers_after=despues)
        informe["review_bpb"]["after"] = bpb(s.params, s.cfg, repaso, n_windows=4)
        guardar(ruta, informe, t0)

    for tipo in TIPOS:
        fases = [texto_fase("before", informe["before"][tipo])]

        if informe["after"]:
            fases.append(texto_fase("after", informe["after"][tipo]))

        print(f"{tipo:6}  " + "  ->  ".join(fases))

    repaso_bpb = informe["review_bpb"]
    print(f"review  before {repaso_bpb['before']:.3f} bpb"
          + (f"  ->  after {repaso_bpb['after']:.3f} bpb" if informe["after"] else ""))
    print(f"{'learned' if informe['after'] else 'rejected: the weights stay as they were'} | "
          f"report: {ruta}")
    return 0 if informe["after"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
