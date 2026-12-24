"""Modes: how much the session does without asking. No decorative labels."""

import io
import json
from pathlib import Path

import pytest

from gravity import corregir, learn, model, modos, recuerdos, repl
from gravity.io import save

TINY = {"vocab": 256, "ctx": 32, "d_model": 32, "d_ff": 64, "n_layer": 1, "n_head": 2}


def make_session(tmp_path, **kwargs):
    base = save(tmp_path / "tiny.npz", model.init_params(TINY, 0), dict(TINY),
                meta={"name": "gravity"})
    salida = io.StringIO()
    return repl.Sesion(base, out=salida, color=False, stats=False, **kwargs), salida


def veredicto(aceptado=True):
    return {
        "before": {"new_bpb": 2.0, "replay_bpb": 1.0},
        "after": {"new_bpb": 1.8 if aceptado else 2.1, "replay_bpb": 1.01},
        "accepted": aceptado,
    }


def test_resolve_understands_aliases_and_rejects_unknown():
    assert modos.resolver("plan").nombre == "plan"
    assert modos.resolver("ask").nombre == "ask"
    assert modos.resolver("readonly").nombre == "read-only"
    assert modos.resolver("yolo").nombre == "bypass"

    with pytest.raises(KeyError):
        modos.resolver("modo-inventado")


def test_setting_is_saved_and_read(tmp_path, monkeypatch):
    ajustes = tmp_path / "settings.json"
    monkeypatch.setattr(modos, "AJUSTES", ajustes)
    modos.recordar(modos.PLAN)
    assert json.loads(ajustes.read_text())["mode"] == "plan"
    assert modos.modo_guardado().nombre == "plan"


def test_plan_neither_learns_nor_writes(tmp_path, monkeypatch):
    sesion, salida = make_session(tmp_path, modo="plan", hilo=False, umbral=32)
    llamado = []
    monkeypatch.setattr(learn, "aprender", lambda *a, **k: llamado.append(1))
    sesion.linea("esto es una frase larga que en modo auto sería material de entrenamiento")
    assert llamado == []
    assert "en plan no aprendo" in salida.getvalue()


def test_plan_reports_correction_without_touching_files(tmp_path, monkeypatch):
    sesion, salida = make_session(tmp_path, modo="plan", hilo=False)
    escrito = []
    monkeypatch.setattr(corregir, "apuntar", lambda *a, **k: escrito.append(a))
    sesion.preguntar("quien eres")
    sesion.linea("no, se dice soy gravity")
    assert escrito == []
    assert "apuntaría" in salida.getvalue()


def test_read_only_records_nothing(tmp_path, monkeypatch):
    sesion, salida = make_session(tmp_path, modo="read-only", hilo=False)
    monkeypatch.setattr(corregir, "apuntar", lambda *a, **k: pytest.fail("no debería escribir"))
    sesion.preguntar("quien eres")
    sesion.linea("no, es soy gravity")
    assert "no apunto correcciones" in salida.getvalue()


def test_read_only_reads_the_memory_but_never_writes_it(tmp_path):
    # A random model knows nothing: with umbral_sabe 99 every question gets «no lo sé».
    memoria = recuerdos.Recuerdos()
    memoria.atender("me llamo Lucía")
    memoria.corregir("¿Quién escribió el Quijote?", "Cervantes")
    antes = (tmp_path / "recuerdos.json").read_bytes()
    sesion, _ = make_session(tmp_path, modo="read-only", hilo=False)
    sesion.umbral_sabe = 99.0
    assert sesion.preguntar("¿Cuál es la capital de Mongolia?") == "no lo sé."
    sesion.linea("Ulán Bator")
    sesion.preguntar("quien eres")
    sesion.linea("no, es soy gravity")

    for frase in ("me llamo Ana", "mi color favorito es el azul",
                  "recuerda que Toby es mi perro", "olvida lo que sabes de mí"):
        assert sesion.preguntar(frase) == recuerdos.SOLO_LECTURA

    assert sesion.preguntar("¿cómo me llamo?") == "te llamas Lucía."
    assert sesion.preguntar("quien escribio el quijote") == "Cervantes"
    assert (tmp_path / "recuerdos.json").read_bytes() == antes


def test_switching_around_no_lo_se_stores_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(modos, "AJUSTES", tmp_path / "settings.json")
    sesion, _ = make_session(tmp_path, hilo=False)
    sesion.umbral_sabe = 99.0
    assert sesion.preguntar("¿Cuál es la capital de Mongolia?") == repl.NO_LO_SE
    sesion.linea("read-only")
    sesion.linea("me llamo Ana")
    assert sesion.preguntar("¿Cuál es la capital de Francia?") == "no lo sé."
    sesion.linea("auto")
    sesion.linea("hola, qué tal")
    assert not (tmp_path / "recuerdos.json").exists()


def test_correction_refused_in_read_only_applies_after_switching(tmp_path, monkeypatch):
    monkeypatch.setattr(modos, "AJUSTES", tmp_path / "settings.json")
    sesion, _ = make_session(tmp_path, modo="read-only", hilo=False)
    sesion.preguntar("¿quién escribió el Quijote?")
    assert sesion.preguntar("no, fue Cervantes") == recuerdos.SOLO_LECTURA
    sesion.linea("auto")
    sesion.linea("no, fue Cervantes")
    assert sesion.preguntar("Quién escribió el Quijote") == "fue Cervantes"


def test_bypass_learns_from_almost_nothing(tmp_path, monkeypatch):
    sesion, salida = make_session(tmp_path, modo="bypass", hilo=False)
    antes = Path(sesion.weights).read_bytes()
    monkeypatch.setattr(
        learn, "aprender",
        lambda params, cfg, raw, replay, **k: ({k2: v + 0.5 for k2, v in params.items()},
                                               cfg, veredicto(True)))
    assert sesion.auto.umbral == modos.BYPASS.umbral
    sesion.linea("doce letras o más")
    assert Path(sesion.weights).read_bytes() != antes
    assert "aprendido" in salida.getvalue()


def test_ask_mode_requests_permission_before_saving(tmp_path, monkeypatch):
    sesion, salida = make_session(tmp_path, modo="ask", hilo=False, umbral=32,
                                  preguntable=True)
    antes = Path(sesion.weights).read_bytes()
    monkeypatch.setattr(learn, "aprender",
                        lambda params, cfg, raw, replay, **k: (params, cfg, veredicto(True)))

    def aprender_tocado(params, cfg, raw, replay, **k):
        return ({k2: v + 0.5 for k2, v in params.items()}, cfg, veredicto(True))

    monkeypatch.setattr(learn, "aprender", aprender_tocado)
    monkeypatch.setattr("builtins.input", lambda *a, **k: "n")
    sesion.linea("esta frase pasa el umbral pero di que no y no se guarda")
    assert Path(sesion.weights).read_bytes() == antes
    assert "no guardado" in salida.getvalue()

    monkeypatch.setattr("builtins.input", lambda *a, **k: "s")
    sesion.linea("esta otra frase vuelve a pasar el umbral y ahora sí se guarda")
    assert Path(sesion.weights).read_bytes() != antes


def test_mode_change_is_remembered(tmp_path, monkeypatch):
    ajustes = tmp_path / "settings.json"
    monkeypatch.setattr(modos, "AJUSTES", ajustes)
    sesion, salida = make_session(tmp_path, hilo=False)
    sesion.linea("/mode plan")
    assert sesion.modo.nombre == "plan"
    assert sesion.auto.modo.nombre == "plan"
    assert json.loads(ajustes.read_text())["mode"] == "plan"
    sesion.linea("/auto")
    assert sesion.modo.nombre == "auto"
    sesion.linea("/mode")
    assert "modo auto" in salida.getvalue()


def test_shell_works_in_auto_and_is_blocked_in_plan(tmp_path):
    sesion, salida = make_session(tmp_path, modo="auto")
    sesion.linea("!echo hola-desde-el-shell")
    assert "hola-desde-el-shell" in salida.getvalue()

    otra, salida2 = make_session(tmp_path / "otra", modo="plan")
    otra.linea("!echo prohibido")
    assert "prohibido" not in salida2.getvalue()
    assert "no ejecuta comandos" in salida2.getvalue()


def test_single_word_switches_mode(tmp_path, monkeypatch):
    sesion, salida = make_session(tmp_path, hilo=False)
    monkeypatch.setattr(modos, "AJUSTES", tmp_path / "settings.json")
    sesion.linea("plan")
    assert sesion.modo.nombre == "plan"
    sesion.linea("auto")
    assert sesion.modo.nombre == "auto"
    # a sentence that starts with the word changes nothing: it goes to the model
    sesion.linea("plan de huida para el domingo")
    assert sesion.modo.nombre == "auto"


def test_plan_warns_once_and_tracks_what_it_would_learn(tmp_path, monkeypatch):
    sesion, salida = make_session(tmp_path, modo="plan", hilo=False)
    sesion.linea("una frase larga que en auto sería material de entrenamiento")
    sesion.linea("otra frase larga distinta que tampoco se aprende en plan")
    texto = salida.getvalue()
    assert texto.count("en plan no aprendo") == 1
    assert sesion.auto.plan_bytes > 80
    sesion.linea("/model")
    assert "en plan habría aprendido" in salida.getvalue()


def test_read_only_refuses_commands_and_reminders_that_write(tmp_path, monkeypatch):
    sesion, salida = make_session(tmp_path, modo="read-only", hilo=False)
    notas = tmp_path / "notas.txt"
    notas.write_text("una frase que se podría aprender. " * 60, encoding="utf-8")

    def nunca(*args, **kwargs):
        pytest.fail("read-only no debería escribir")

    for modulo, nombre in ((corregir, "apuntar"), (learn, "aprender"), (repl, "save")):
        monkeypatch.setattr(modulo, nombre, nunca)

    monkeypatch.setattr("gravity.evolve.main", nunca)
    sesion.flotantes, sesion.pendiente = sesion.params, True  # learned before switching

    for orden in ('/fix quién eres --right "soy Gravity"', f"/learn {notas}", "/save", "/evolve"):
        sesion.linea(orden)

    assert salida.getvalue().count("en modo lectura no hago") == 4

    for frase in ("recuérdame en 10 minutos que saque la ropa", "temporizador de 5 minutos",
                  "borra los recordatorios"):
        assert sesion.preguntar(frase).startswith("en modo lectura no toco los recordatorios")

    assert sesion.preguntar("qué tengo pendiente") == "no tienes nada pendiente"
    assert not (tmp_path / "tareas.json").exists()
