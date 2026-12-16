"""Lo que Gravity hace sin comandos: aprender de ti, de tus correcciones y mejorarse."""

import io
from pathlib import Path

import numpy as np
import pytest

from gravity import autopiloto, corregir, learn, model, repl
from gravity.io import load, save

TINY = {"vocab": 256, "ctx": 32, "d_model": 32, "d_ff": 64, "n_layer": 1, "n_head": 2}


def make_session(tmp_path, **kwargs):
    base = save(tmp_path / "tiny.npz", model.init_params(TINY, 0), dict(TINY), meta={"name": "gravity"})
    salida = io.StringIO()
    return repl.Sesion(base, out=salida, color=False, stats=False, **kwargs), salida


def veredicto(aceptado=True):
    return {
        "before": {"new_bpb": 2.000, "replay_bpb": 1.000},
        "after": {"new_bpb": 1.800 if aceptado else 2.100, "replay_bpb": 1.010},
        "accepted": aceptado,
    }


# --------------------------------------------------------------------- #
# heurísticas
# --------------------------------------------------------------------- #
def test_parece_correccion_reconoce_la_queja():
    for texto in ("no, es una ia", "No es eso", "mal, se dice gravity",
                  "te equivocaste", "en realidad soy gravity", "eso no es cierto"):
        assert autopiloto.parece_correccion(texto), texto
    for texto in ("hola", "¿cómo estás?", "cuéntame un cuento", "norte"):
        assert not autopiloto.parece_correccion(texto), texto


def test_limpiar_correccion_quita_la_queja():
    assert autopiloto.limpiar_correccion("no, es que soy Gravity") == "soy Gravity"
    assert autopiloto.limpiar_correccion("no, es soy Gravity") == "soy Gravity"
    assert autopiloto.limpiar_correccion("te equivocaste: soy Gravity") == "soy Gravity"
    assert autopiloto.limpiar_correccion("soy Gravity") == "soy Gravity"


def test_extraer_rutas_solo_devuelve_lo_que_existe(tmp_path):
    real = tmp_path / "notas.txt"
    real.write_text("algo", encoding="utf-8")
    rutas = autopiloto.extraer_rutas(f"aprende de {real} y de /no/existe.txt")
    assert rutas == [real]


# --------------------------------------------------------------------- #
# la pasada automática
# --------------------------------------------------------------------- #
def test_no_lanza_pasada_sin_material_suficiente(tmp_path, monkeypatch):
    sesion, salida = make_session(tmp_path, hilo=False, umbral=10_000, pasos=2)
    llamado = []
    monkeypatch.setattr(learn, "aprender", lambda *a, **k: llamado.append(1))
    sesion.linea("me llamo lucía y esto es una frase larga para aprender")
    assert llamado == []
    assert sesion.auto is not None and len(sesion.auto.material) > 0


def test_pasada_aceptada_guarda_el_checkpoint_sin_comando(tmp_path, monkeypatch):
    sesion, salida = make_session(tmp_path, hilo=False, umbral=48, pasos=3)
    antes = Path(sesion.weights).read_bytes()
    monkeypatch.setattr(learn, "aprender",
                        lambda params, cfg, raw, replay, **k: ({k2: v + 0.5 for k2, v in params.items()},
                                                               cfg, veredicto(True)))
    sesion.linea("esta frase es bastante larga para pasar el umbral de aprendizaje")
    assert "aprendido" in salida.getvalue()
    assert Path(sesion.weights).read_bytes() != antes
    _, cfg, _ = load(sesion.weights)
    assert cfg["d_model"] == TINY["d_model"]


def test_pasada_rechazada_no_escribe_nada(tmp_path, monkeypatch):
    sesion, salida = make_session(tmp_path, hilo=False, umbral=48, pasos=3)
    antes = Path(sesion.weights).read_bytes()
    monkeypatch.setattr(learn, "aprender",
                        lambda params, cfg, raw, replay, **k: (params, cfg, veredicto(False)))
    sesion.linea("otra frase suficientemente larga como para intentar aprender algo")
    assert "descartado" in salida.getvalue()
    assert Path(sesion.weights).read_bytes() == antes


# --------------------------------------------------------------------- #
# aprender de un error, sin escribir /corregir
# --------------------------------------------------------------------- #
def test_corregirle_a_mano_apunta_la_correccion_sola(tmp_path, monkeypatch):
    sesion, salida = make_session(tmp_path, hilo=False, umbral=10_000)
    visto = {}
    monkeypatch.setattr(corregir, "apuntar",
                        lambda pregunta, mala, buena: visto.update(
                            pregunta=pregunta, mala=mala, buena=buena))
    respuesta = sesion.preguntar("quien eres")
    sesion.linea("no, se dice soy gravity")
    assert visto["pregunta"] == "quien eres"
    assert visto["mala"] == respuesta
    assert visto["buena"] == "soy gravity"
    assert "apuntado el fallo" in salida.getvalue()


def test_sin_auto_no_hay_nada_escondido(tmp_path):
    sesion, _ = make_session(tmp_path, auto=False)
    assert sesion.auto is None
    sesion.linea("esta frase larga no debería guardarse en ningún sitio")
    assert sesion._ultima_pregunta  # la conversación sí ocurre

def test_cerrar_no_lanza_automejora_en_modo_sincrono(tmp_path, monkeypatch):
    """Sin hilo no hay procesos sueltos: los tests y el modo --entrada no deben lanzar nada."""
    arrancado = []
    monkeypatch.setattr(autopiloto.subprocess, "Popen", lambda *a, **k: arrancado.append(a))
    sesion, _ = make_session(tmp_path, hilo=False, umbral=10_000)
    sesion.auto.turnos = 10
    sesion.cerrar()
    assert arrancado == []
