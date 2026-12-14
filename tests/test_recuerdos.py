"""Lo que Gravity sabe del usuario y lo que ya le corrigieron: sin pasar por el modelo."""

import io

import pytest

from gravity import model, repl, ui
from gravity.io import save
from gravity.recuerdos import Recuerdos, clave

TINY = {"vocab": 256, "ctx": 32, "d_model": 32, "d_ff": 64, "n_layer": 1, "n_head": 2}


def test_nombre_hechos_notas_y_olvido(tmp_path):
    r = Recuerdos(tmp_path / "r.json")
    assert r.atender("¿cómo me llamo?") == "no me lo has dicho. ¿cómo te llamas?"
    assert r.atender("Me llamo David") == "encantado, David. me acuerdo."
    assert r.atender("como me llamo") == "te llamas David."
    assert r.atender("what's my name?") == "te llamas David."
    assert r.atender("mi color favorito es el azul") == "apuntado: tu color favorito es el azul."
    assert r.atender("¿Cuál es mi color favorito?") == "tu color favorito es el azul."
    assert r.atender("recuerda que Toby es mi perro") == "apuntado: Toby es mi perro."
    resumen = r.atender("¿qué sabes de mí?")
    assert "David" in resumen and "azul" in resumen and "Toby" in resumen
    assert Recuerdos(tmp_path / "r.json").atender("como me llamo") == "te llamas David."  # en disco
    assert r.atender("olvida lo que sabes de mí").startswith("hecho")
    assert r.atender("como me llamo") == "no me lo has dicho. ¿cómo te llamas?"


@pytest.mark.parametrize("frase", ["soy programador", "hola", "¿qué hora es?", "escribe un poema"])
def test_lo_demas_va_al_modelo(tmp_path, frase):
    assert Recuerdos(tmp_path / "r.json").atender(frase) is None


def test_una_correccion_sirve_para_la_misma_pregunta(tmp_path):
    r = Recuerdos(tmp_path / "r.json")
    r.corregir("¿Quién escribió el Quijote?", "Cervantes")
    assert clave("quien escribio el quijote") == clave("¿Quién escribió el Quijote?")
    assert r.atender("quien escribio el quijote") == "Cervantes"


def test_la_sesion_aprende_del_error_al_momento(tmp_path):
    base = save(tmp_path / "tiny.npz", model.init_params(TINY, 0), dict(TINY), meta={"name": "gravity"})
    out = io.StringIO()
    s = repl.Sesion(base, out=out, color=False, stats=False, auto=True, hilo=False,
                    evolve_al_salir=False)
    try:
        s.linea("¿quién escribió el Quijote?")
        s.linea("no, fue Cervantes")
        assert "la próxima vez lo diré así" in out.getvalue()
        assert s.auto.correcciones  # y entra en el material para los pesos
        assert s.preguntar("Quién escribió el Quijote") == "fue Cervantes"
        s.linea("me llamo Ana")
        assert s.preguntar("¿cómo me llamo?") == "te llamas Ana."
    finally:
        s.cerrar()


def test_la_ventana_del_movil_tambien_recuerda(tmp_path):
    base = save(tmp_path / "tiny.npz", model.init_params(TINY, 0), dict(TINY), meta={"name": "gravity"})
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
def test_que_es_una_pregunta(frase, es):
    assert repl.parece_pregunta(frase) is es


def test_no_lo_se_y_aprende_tu_respuesta(tmp_path):
    base = save(tmp_path / "tiny.npz", model.init_params(TINY, 0), dict(TINY), meta={"name": "gravity"})
    out = io.StringIO()
    s = repl.Sesion(base, out=out, color=False, stats=False, auto=True, hilo=False,
                    evolve_al_salir=False)
    s.umbral_sabe = 99.0  # un modelo al azar no sabe nada: siempre «no lo sé»
    try:
        assert s.preguntar("¿Cuál es la capital de Mongolia?") == repl.NO_LO_SE
        s.linea("Ulán Bator")
        assert "me lo guardo" in out.getvalue()
        assert s.auto.correcciones == 1  # también va al material de los pesos
        assert s.preguntar("cual es la capital de mongolia") == "Ulán Bator"
        md = (tmp_path / "MEMORY.md").read_text("utf-8")
        assert "¿Cuál es la capital de Mongolia? → Ulán Bator" in md
        # Si en vez de contestar pregunta otra cosa, no se guarda nada raro.
        assert s.preguntar("¿cuánto es 37 por 12?") == repl.NO_LO_SE
        assert s.preguntar("¿y la de Francia?") == repl.NO_LO_SE
        assert "37 por 12" not in (tmp_path / "MEMORY.md").read_text("utf-8")
    finally:
        s.cerrar()
