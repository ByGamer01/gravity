import pytest

from gravity import recuerdos, tareas


@pytest.fixture(autouse=True)
def _agenda_aparte(tmp_path, monkeypatch):
    # Ningún test escribe recordatorios en el ~/.gravity de quien los corre.
    monkeypatch.setattr(tareas, "RUTA", tmp_path / "tareas.json")
    monkeypatch.setattr(recuerdos, "RUTA", tmp_path / "recuerdos.json")
