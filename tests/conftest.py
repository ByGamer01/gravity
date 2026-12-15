import pytest

from gravity import corregir, recuerdos, tareas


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
