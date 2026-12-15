"""Los tests de siempre comprueban los textos en español; los de inglés lo piden ellos."""

import pytest

from gravity import corregir, idioma, recuerdos, tareas


@pytest.fixture(autouse=True)
def en_espanol(monkeypatch):
    monkeypatch.setattr(idioma, "ACTUAL", "es")
    monkeypatch.setattr(idioma, "cargar", lambda: idioma.poner("es"))


@pytest.fixture(autouse=True)
def _agenda_aparte(tmp_path, monkeypatch):
    # Ningún test escribe recordatorios en el ~/.gravity de quien los corre.
    monkeypatch.setattr(tareas, "RUTA", tmp_path / "tareas.json")
    monkeypatch.setattr(recuerdos, "RUTA", tmp_path / "recuerdos.json")
    # Ni las correcciones de prueba en data/chat ni en weights/errores.jsonl de verdad.
    monkeypatch.setattr(corregir.apuntar, "__defaults__",
                        (tmp_path / "errores.jsonl", tmp_path / "correcciones.txt"))
    # Ni rondas de evolve de verdad en segundo plano al cerrar una sesión de prueba
    # (escribían weights/evolve-log.jsonl con rutas de la máquina).
    monkeypatch.setenv("GRAVITY_AUTO_EVOLVE", "0")
