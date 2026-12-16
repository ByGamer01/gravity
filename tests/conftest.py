"""Tests check the Spanish strings by default; English tests opt in explicitly."""

import pytest

from gravity import corregir, idioma, recuerdos, tareas


@pytest.fixture(autouse=True)
def en_espanol(monkeypatch):
    monkeypatch.setattr(idioma, "ACTUAL", "es")
    monkeypatch.setattr(idioma, "cargar", lambda: idioma.poner("es"))


@pytest.fixture(autouse=True)
def _agenda_aparte(tmp_path, monkeypatch):
    # No test writes reminders into the real ~/.gravity of whoever runs them.
    monkeypatch.setattr(tareas, "RUTA", tmp_path / "tareas.json")
    monkeypatch.setattr(recuerdos, "RUTA", tmp_path / "recuerdos.json")
    # Nor test corrections into the real data/chat or weights/errores.jsonl.
    monkeypatch.setattr(corregir.apuntar, "__defaults__",
                        (tmp_path / "errores.jsonl", tmp_path / "correcciones.txt"))
    # Nor real background evolve rounds when a test session closes
    # (they wrote weights/evolve-log.jsonl with local paths).
    monkeypatch.setenv("GRAVITY_AUTO_EVOLVE", "0")
