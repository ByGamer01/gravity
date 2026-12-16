"""What Gravity does without commands: learn from the user, from corrections, and improve itself."""

import io
from pathlib import Path

import numpy as np
import pytest

from gravity import autopiloto, corregir, learn, model, repl
from gravity.io import load, save

TINY = {"vocab": 256, "ctx": 32, "d_model": 32, "d_ff": 64, "n_layer": 1, "n_head": 2}


def make_session(tmp_path, **kwargs):
    base = save(tmp_path / "tiny.npz", model.init_params(TINY, 0), dict(TINY),
                meta={"name": "gravity"})
    salida = io.StringIO()
    return repl.Sesion(base, out=salida, color=False, stats=False, **kwargs), salida


def veredicto(aceptado=True):
    return {
        "before": {"new_bpb": 2.000, "replay_bpb": 1.000},
        "after": {"new_bpb": 1.800 if aceptado else 2.100, "replay_bpb": 1.010},
        "accepted": aceptado,
    }


# --------------------------------------------------------------------- #
# heuristics
# --------------------------------------------------------------------- #
def test_looks_like_correction_detects_complaint():
    for texto in ("no, es una ia", "No es eso", "mal, se dice gravity",
                  "te equivocaste", "en realidad soy gravity", "eso no es cierto"):
        assert autopiloto.parece_correccion(texto), texto

    for texto in ("hola", "¿cómo estás?", "cuéntame un cuento", "norte"):
        assert not autopiloto.parece_correccion(texto), texto


def test_clean_correction_strips_complaint():
    assert autopiloto.limpiar_correccion("no, es que soy Gravity") == "soy Gravity"
    assert autopiloto.limpiar_correccion("no, es soy Gravity") == "soy Gravity"
    assert autopiloto.limpiar_correccion("te equivocaste: soy Gravity") == "soy Gravity"
    assert autopiloto.limpiar_correccion("soy Gravity") == "soy Gravity"


def test_extract_paths_returns_only_existing(tmp_path):
    real = tmp_path / "notas.txt"
    real.write_text("algo", encoding="utf-8")
    rutas = autopiloto.extraer_rutas(f"aprende de {real} y de /no/existe.txt")
    assert rutas == [real]


# --------------------------------------------------------------------- #
# the automatic pass
# --------------------------------------------------------------------- #
def test_no_pass_without_enough_material(tmp_path, monkeypatch):
    sesion, salida = make_session(tmp_path, hilo=False, umbral=10_000, pasos=2)
    llamado = []
    monkeypatch.setattr(learn, "aprender", lambda *a, **k: llamado.append(1))
    sesion.linea("me llamo david y esto es una frase larga para aprender")
    assert llamado == []
    assert sesion.auto is not None and len(sesion.auto.material) > 0


def test_accepted_pass_saves_checkpoint_without_command(tmp_path, monkeypatch):
    sesion, salida = make_session(tmp_path, hilo=False, umbral=48, pasos=3)
    antes = Path(sesion.weights).read_bytes()
    monkeypatch.setattr(
        learn, "aprender",
        lambda params, cfg, raw, replay, **k: ({k2: v + 0.5 for k2, v in params.items()},
                                               cfg, veredicto(True)))
    sesion.linea("esta frase es bastante larga para pasar el umbral de aprendizaje")
    assert "aprendido" in salida.getvalue()
    assert Path(sesion.weights).read_bytes() != antes
    _, cfg, _ = load(sesion.weights)
    assert cfg["d_model"] == TINY["d_model"]


def test_rejected_pass_writes_nothing(tmp_path, monkeypatch):
    sesion, salida = make_session(tmp_path, hilo=False, umbral=48, pasos=3)
    antes = Path(sesion.weights).read_bytes()
    monkeypatch.setattr(learn, "aprender",
                        lambda params, cfg, raw, replay, **k: (params, cfg, veredicto(False)))
    sesion.linea("otra frase suficientemente larga como para intentar aprender algo")
    assert "descartado" in salida.getvalue()
    assert Path(sesion.weights).read_bytes() == antes


# --------------------------------------------------------------------- #
# learning from a mistake without typing /corregir
# --------------------------------------------------------------------- #
def test_manual_correction_is_recorded_automatically(tmp_path, monkeypatch):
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


def test_without_auto_nothing_hidden_happens(tmp_path):
    sesion, _ = make_session(tmp_path, auto=False)
    assert sesion.auto is None
    sesion.linea("esta frase larga no debería guardarse en ningún sitio")
    assert sesion._ultima_pregunta  # the conversation still happens

def test_close_does_not_spawn_self_improvement_in_sync_mode(tmp_path, monkeypatch):
    """Without a thread there are no stray processes.

    Tests and --entrada mode must not spawn anything.
    """
    arrancado = []
    monkeypatch.setattr(autopiloto.subprocess, "Popen", lambda *a, **k: arrancado.append(a))
    sesion, _ = make_session(tmp_path, hilo=False, umbral=10_000)
    sesion.auto.turnos = 10
    sesion.cerrar()
    assert arrancado == []
