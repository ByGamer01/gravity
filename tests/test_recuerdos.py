"""What Gravity knows about the user and past corrections, answered without the model."""

import io

import pytest

from gravity import model, repl, ui
from gravity.io import save
from gravity.recuerdos import Recuerdos, clave

TINY = {"vocab": 256, "ctx": 32, "d_model": 32, "d_ff": 64, "n_layer": 1, "n_head": 2}


def test_name_facts_notes_and_forgetting(tmp_path):
    r = Recuerdos(tmp_path / "r.json")
    assert r.atender("¿cómo me llamo?") == "no me lo has dicho. ¿cómo te llamas?"
    assert r.atender("Me llamo Lucía") == "encantado, Lucía. me acuerdo."
    assert r.atender("como me llamo") == "te llamas Lucía."
    assert r.atender("what's my name?") == "te llamas Lucía."
    assert r.atender("mi color favorito es el azul") == "apuntado: tu color favorito es el azul."
    assert r.atender("¿Cuál es mi color favorito?") == "tu color favorito es el azul."
    assert r.atender("recuerda que Toby es mi perro") == "apuntado: Toby es mi perro."
    resumen = r.atender("¿qué sabes de mí?")
    assert "Lucía" in resumen and "azul" in resumen and "Toby" in resumen
    # persisted on disk
    assert Recuerdos(tmp_path / "r.json").atender("como me llamo") == "te llamas Lucía."
    assert r.atender("olvida lo que sabes de mí").startswith("hecho")
    assert r.atender("como me llamo") == "no me lo has dicho. ¿cómo te llamas?"


@pytest.mark.parametrize("frase",
                         ["soy programador", "hola", "¿qué hora es?", "escribe un poema"])
def test_everything_else_goes_to_the_model(tmp_path, frase):
    assert Recuerdos(tmp_path / "r.json").atender(frase) is None


def test_correction_applies_to_the_same_question(tmp_path):
    r = Recuerdos(tmp_path / "r.json")
    r.corregir("¿Quién escribió el Quijote?", "Cervantes")
    assert clave("quien escribio el quijote") == clave("¿Quién escribió el Quijote?")
    assert r.atender("quien escribio el quijote") == "Cervantes"


def test_session_learns_from_mistake_immediately(tmp_path):
    base = save(tmp_path / "tiny.npz", model.init_params(TINY, 0), dict(TINY),
                meta={"name": "gravity"})
    out = io.StringIO()
    s = repl.Sesion(base, out=out, color=False, stats=False, auto=True, hilo=False,
                    evolve_al_salir=False)

    try:
        s.linea("¿quién escribió el Quijote?")
        s.linea("no, fue Cervantes")
        assert "la próxima vez lo diré así" in out.getvalue()
        assert s.auto.correcciones  # and is added to the weight-training material
        assert s.preguntar("Quién escribió el Quijote") == "fue Cervantes"
        s.linea("me llamo Ana")
        assert s.preguntar("¿cómo me llamo?") == "te llamas Ana."
    finally:
        s.cerrar()


def test_mobile_window_also_remembers(tmp_path):
    base = save(tmp_path / "tiny.npz", model.init_params(TINY, 0), dict(TINY),
                meta={"name": "gravity"})
    interfaz = ui.Interfaz(weights=base, salida=io.StringIO())

    try:
        interfaz.responder("me llamo Ana")
        assert interfaz.responder("cómo me llamo")["respuesta"] == "te llamas Ana."
    finally:
        interfaz.sesion.cerrar()


@pytest.mark.parametrize("frase, es", [
    ("¿cuál es la capital de Mongolia?", True), ("quien gano el mundial de 1982", True),
    ("what is a robot?", True), ("¿qué tal?", False), ("¿quién eres?", False),
    ("hola", False), ("escribe un poema", False),
])
def test_what_counts_as_a_question(frase, es):
    assert repl.parece_pregunta(frase) is es


def test_says_i_dont_know_and_learns_the_answer(tmp_path):
    # a random model knows nothing: with umbral_sabe 99 it always says "I don't know"
    base = save(tmp_path / "tiny.npz", model.init_params(TINY, 0), dict(TINY),
                meta={"name": "gravity"})
    out = io.StringIO()
    s = repl.Sesion(base, out=out, color=False, stats=False, auto=True, hilo=False,
                    evolve_al_salir=False)
    s.umbral_sabe = 99.0

    try:
        assert s.preguntar("¿Cuál es la capital de Mongolia?") == repl.NO_LO_SE
        s.linea("Ulán Bator")
        assert "me lo guardo" in out.getvalue()
        assert s.auto.correcciones == 1  # also added to the weight-training material
        assert s.preguntar("cual es la capital de mongolia") == "Ulán Bator"
        md = (tmp_path / "MEMORY.md").read_text("utf-8")
        assert "¿Cuál es la capital de Mongolia? → Ulán Bator" in md
        # If the user asks something else instead of answering, nothing spurious is stored.
        assert s.preguntar("¿cuánto es 37 por 12?") == repl.NO_LO_SE
        assert s.preguntar("¿y la de Francia?") == repl.NO_LO_SE
        assert "37 por 12" not in (tmp_path / "MEMORY.md").read_text("utf-8")
    finally:
        s.cerrar()
