"""Los tests de siempre comprueban los textos en español; los de inglés lo piden ellos."""

import pytest

from gravity import idioma


@pytest.fixture(autouse=True)
def en_espanol(monkeypatch):
    monkeypatch.setattr(idioma, "ACTUAL", "es")
    monkeypatch.setattr(idioma, "cargar", lambda: idioma.poner("es"))
