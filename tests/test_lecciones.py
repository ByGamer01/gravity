"""data/lecciones: /learn keeps the recaps aside as its exam and trains on every lesson."""

import json
from pathlib import Path

from gravity.data import read_bytes
from gravity.learn import split_material

LECCIONES = Path(__file__).resolve().parent.parent / "data" / "lecciones"


def test_the_exam_is_the_recaps_and_every_lesson_is_trained():
    entreno, examen = split_material(read_bytes(LECCIONES))
    temas = json.loads((LECCIONES / "preguntas.json").read_text(encoding="utf-8"))

    assert (LECCIONES / "99-repaso.txt").read_bytes().endswith(examen)
    assert sum(len(t["conceptos"]) for t in temas) == 134

    for tema in temas:
        for c in tema["conceptos"]:
            for q in c["preguntas"]:
                assert f"<usuario> {q}\n<gravity> {c['respuesta']}\n".encode() in entreno

            assert c["respuesta"].encode() not in examen
            assert c["pregunta_prueba"].encode() not in entreno + examen
