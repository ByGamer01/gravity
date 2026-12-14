"""Recordatorios y temporizadores: frases en español, sin pasar por el modelo."""

import io
import time
from datetime import datetime

import pytest

from gravity import model, repl, tareas, ui
from gravity.io import save
from gravity.tareas import Agenda, interpretar

AHORA = datetime(2026, 12, 13, 12, 0, 0).timestamp()


@pytest.mark.parametrize("frase, segundos, que", [
    ("recuérdame en 10 minutos que saque la ropa", 600, "saque la ropa"),
    ("Recuerdame sacar la ropa en 2 horas", 7200, "sacar la ropa"),
    ("avísame en media hora de llamar a Ana", 1800, "llamar a Ana"),
    ("recuérdame en un minuto beber agua", 60, "beber agua"),
    ("pon un temporizador de 30 segundos", 30, "temporizador de 30 segundos"),
    ("temporizador de 5 min", 300, "temporizador de 5 min"),
])
def test_entiende_plazos(frase, segundos, que):
    orden = interpretar(frase, AHORA)
    assert orden == {"accion": "nueva", "cuando": AHORA + segundos, "que": que}


def test_a_las_hoy_y_si_ya_paso_manana():
    hoy = interpretar("avísame a las 18:30 de llamar a Ana", AHORA)
    assert datetime.fromtimestamp(hoy["cuando"]) == datetime(2026, 12, 13, 18, 30)
    assert hoy["que"] == "llamar a Ana"
    manana = interpretar("recuérdame a las 8 regar", AHORA)
    assert datetime.fromtimestamp(manana["cuando"]) == datetime(2026, 12, 14, 8, 0)


@pytest.mark.parametrize("frase", [
    "hola, ¿quién eres?",
    "recuérdame en casa que tengo que estudiar",  # sin plazo: al modelo
    "en 10 minutos salgo",                        # sin «recuérdame»
    "avísame a las 27:00",                        # hora imposible
])
def test_lo_demas_va_al_modelo(frase):
    assert interpretar(frase, AHORA) is None


def test_agenda_guarda_lista_vence_y_borra(tmp_path):
    agenda = Agenda(tmp_path / "t.json")
    assert "te aviso a las 12:10" in agenda.atender("recuérdame en 10 minutos que pare", AHORA)
    agenda.atender("temporizador de 1 hora", AHORA)
    # Otra instancia lee lo mismo: sobrevive a cerrar la sesión.
    otra = Agenda(tmp_path / "t.json")
    assert "en 10 min: pare" in otra.atender("qué tengo pendiente", AHORA)
    assert [t["que"] for t in otra.vencidas(AHORA + 601)] == ["pare"]
    assert otra.vencidas(AHORA + 601) == []
    assert otra.atender("borra los recordatorios", AHORA) == "borrados 1 recordatorios"
    assert otra.atender("qué tengo pendiente", AHORA) == "no tienes nada pendiente"


TINY = {"vocab": 256, "ctx": 32, "d_model": 32, "d_ff": 64, "n_layer": 1, "n_head": 2}


def test_la_sesion_lo_atiende_sin_el_modelo_y_avisa(tmp_path):
    base = save(tmp_path / "tiny.npz", model.init_params(TINY, 0), dict(TINY), meta={"name": "gravity"})
    out = io.StringIO()
    s = repl.Sesion(base, out=out, auto=True, hilo=False, evolve_al_salir=False)
    try:
        s.linea("recuérdame en 1 segundos que mire el horno")
        assert "te aviso" in out.getvalue()
        assert len(s.auto.material) == 0  # una orden no es texto para aprender
        for _ in range(40):
            if "⏰ mire el horno" in out.getvalue():
                break
            time.sleep(0.1)
        assert "⏰ mire el horno" in out.getvalue()
    finally:
        s.cerrar()


def test_la_ventana_los_deja_en_cola(tmp_path):
    base = save(tmp_path / "tiny.npz", model.init_params(TINY, 0), dict(TINY), meta={"name": "gravity"})
    interfaz = ui.Interfaz(weights=base, salida=io.StringIO())
    try:
        r = interfaz.responder("temporizador de 1 segundo")
        assert r["respuesta"].startswith("hecho: te aviso")
        for _ in range(40):
            avisos = interfaz.avisos()["avisos"]
            if avisos:
                break
            time.sleep(0.1)
        assert avisos == ["⏰ temporizador de 1 segundo"]
    finally:
        interfaz.cerrar()
