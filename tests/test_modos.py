"""Los modos: cuánto hace la sesión sin preguntar. Nada de etiquetas decorativas."""

import io
import json
from pathlib import Path

import pytest

from gravity import corregir, learn, model, modos, repl
from gravity.io import save

TINY = {"vocab": 256, "ctx": 32, "d_model": 32, "d_ff": 64, "n_layer": 1, "n_head": 2}


def make_session(tmp_path, **kwargs):
    base = save(tmp_path / "tiny.npz", model.init_params(TINY, 0), dict(TINY), meta={"name": "gravity"})
    salida = io.StringIO()
    return repl.Sesion(base, out=salida, color=False, stats=False, **kwargs), salida


def veredicto(aceptado=True):
    return {
        "before": {"new_bpb": 2.0, "replay_bpb": 1.0},
        "after": {"new_bpb": 1.8 if aceptado else 2.1, "replay_bpb": 1.01},
        "accepted": aceptado,
    }


def test_resolver_entiende_aliases_y_rechaza_lo_desconocido():
    assert modos.resolver("plan").nombre == "plan"
    assert modos.resolver("ask").nombre == "preguntar"
    assert modos.resolver("read-only").nombre == "lectura"
    assert modos.resolver("yolo").nombre == "bypass"
    with pytest.raises(KeyError):
        modos.resolver("modo-inventado")


def test_el_ajuste_se_guarda_y_se_lee(tmp_path, monkeypatch):
    ajustes = tmp_path / "ajustes.json"
    monkeypatch.setattr(modos, "AJUSTES", ajustes)
    modos.recordar(modos.PLAN)
    assert json.loads(ajustes.read_text())["modo"] == "plan"
    assert modos.modo_guardado().nombre == "plan"


def test_plan_no_aprende_ni_escribe(tmp_path, monkeypatch):
    sesion, salida = make_session(tmp_path, modo="plan", hilo=False, umbral=32)
    llamado = []
    monkeypatch.setattr(learn, "aprender", lambda *a, **k: llamado.append(1))
    sesion.linea("esto es una frase larga que en modo auto sería material de entrenamiento")
    assert llamado == []
    assert "en plan no aprendo" in salida.getvalue()


def test_plan_dice_lo_que_corregiria_sin_tocar_los_ficheros(tmp_path, monkeypatch):
    sesion, salida = make_session(tmp_path, modo="plan", hilo=False)
    escrito = []
    monkeypatch.setattr(corregir, "apuntar", lambda *a, **k: escrito.append(a))
    sesion.preguntar("quien eres")
    sesion.linea("no, se dice soy gravity")
    assert escrito == []
    assert "apuntaría" in salida.getvalue()


def test_lectura_no_apunta_nada(tmp_path, monkeypatch):
    sesion, salida = make_session(tmp_path, modo="lectura", hilo=False)
    monkeypatch.setattr(corregir, "apuntar", lambda *a, **k: pytest.fail("no debería escribir"))
    sesion.preguntar("quien eres")
    sesion.linea("no, es soy gravity")
    assert "no apunto correcciones" in salida.getvalue()


def test_bypass_aprende_con_casi_nada(tmp_path, monkeypatch):
    sesion, salida = make_session(tmp_path, modo="bypass", hilo=False)
    antes = Path(sesion.weights).read_bytes()
    monkeypatch.setattr(learn, "aprender",
                        lambda params, cfg, raw, replay, **k: ({k2: v + 0.5 for k2, v in params.items()},
                                                               cfg, veredicto(True)))
    assert sesion.auto.umbral == modos.BYPASS.umbral
    sesion.linea("doce letras o más")
    assert Path(sesion.weights).read_bytes() != antes
    assert "aprendido" in salida.getvalue()


def test_preguntar_pide_permiso_antes_de_guardar(tmp_path, monkeypatch):
    sesion, salida = make_session(tmp_path, modo="preguntar", hilo=False, umbral=32,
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


def test_cambiar_de_modo_se_recuerda(tmp_path, monkeypatch):
    ajustes = tmp_path / "ajustes.json"
    monkeypatch.setattr(modos, "AJUSTES", ajustes)
    sesion, salida = make_session(tmp_path, hilo=False)
    sesion.linea("/modo plan")
    assert sesion.modo.nombre == "plan"
    assert sesion.auto.modo.nombre == "plan"
    assert json.loads(ajustes.read_text())["modo"] == "plan"
    sesion.linea("/auto")
    assert sesion.modo.nombre == "auto"
    sesion.linea("/modo")
    assert "modo auto" in salida.getvalue()


def test_shell_funciona_en_auto_y_se_cierra_en_plan(tmp_path):
    sesion, salida = make_session(tmp_path, modo="auto")
    sesion.linea("!echo hola-desde-el-shell")
    assert "hola-desde-el-shell" in salida.getvalue()

    otra, salida2 = make_session(tmp_path / "otra", modo="plan")
    otra.linea("!echo prohibido")
    assert "prohibido" not in salida2.getvalue()
    assert "no ejecuta comandos" in salida2.getvalue()


def test_una_palabra_suelta_cambia_de_modo(tmp_path, monkeypatch):
    sesion, salida = make_session(tmp_path, hilo=False)
    monkeypatch.setattr(modos, "AJUSTES", tmp_path / "ajustes.json")
    sesion.linea("plan")
    assert sesion.modo.nombre == "plan"
    sesion.linea("auto")
    assert sesion.modo.nombre == "auto"
    # una frase que empieza por la palabra no cambia nada: va al modelo
    sesion.linea("plan de huida para el domingo")
    assert sesion.modo.nombre == "auto"


def test_en_plan_no_avisa_en_cada_mensaje_y_cuenta_lo_que_seria(tmp_path, monkeypatch):
    sesion, salida = make_session(tmp_path, modo="plan", hilo=False)
    sesion.linea("una frase larga que en auto sería material de entrenamiento")
    sesion.linea("otra frase larga distinta que tampoco se aprende en plan")
    texto = salida.getvalue()
    assert texto.count("en plan no aprendo") == 1
    assert sesion.auto.plan_bytes > 80
    sesion.linea("/modelo")
    assert "en plan habría aprendido" in salida.getvalue()
