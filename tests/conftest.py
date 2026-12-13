import pytest

from gravity import tareas


@pytest.fixture(autouse=True)
def _agenda_aparte(tmp_path, monkeypatch):
    # Ningún test escribe recordatorios en el ~/.gravity de quien los corre.
    monkeypatch.setattr(tareas, "RUTA", tmp_path / "tareas.json")
