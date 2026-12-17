"""CLI modes: how much Gravity does without asking the user.

Modes are not labels: each one changes what the autopilot may touch (learning,
saving the checkpoint, launching self-improvement) and whether it asks first.

- `auto` (default): learns from what the user says, saves whatever passes the
  exam and runs one self-improvement round on exit. No prompts.
- `ask`: same, but every write asks for confirmation.
- `plan`: touches nothing. Reports what it would do (how much material there is,
  what it would correct, what it would save) and keeps chatting.
- `read-only`: neither writes nor executes; only talks.
- `bypass`: no prompts and no threshold: learns on every message, saves as soon
  as the exam accepts and runs self-improvement on exit even after one turn.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

AJUSTES = Path(os.environ.get("GRAVITY_HOME", Path.home() / ".gravity")) / "settings.json"


@dataclass(frozen=True)
class Modo:
    # `summary`: English version of `resumen`.
    nombre: str
    aprende: bool
    pregunta: bool
    guarda: bool
    evoluciona: bool
    corrige: bool
    shell: bool
    umbral: int | None
    turnos_evolve: int
    resumen: str
    summary: str = ""

    @property
    def etiqueta(self) -> str:
        return self.nombre

    @property
    def descripcion(self) -> str:
        from .idioma import t

        return t(self.resumen, self.summary or self.resumen)


AUTO = Modo(
    "auto", aprende=True, pregunta=False, guarda=True, evoluciona=True, corrige=True,
    shell=True, umbral=None, turnos_evolve=4,
    resumen="aprende, guarda lo que pasa el examen y se mejora al salir",
    summary="learns, keeps what passes the test and improves itself on exit",
)
PREGUNTAR = Modo(
    "ask", aprende=True, pregunta=True, guarda=True, evoluciona=False, corrige=True,
    shell=True, umbral=None, turnos_evolve=4,
    resumen="igual que auto, pero pregunta antes de escribir o ejecutar",
    summary="like auto, but asks before writing or running anything",
)
PLAN = Modo(
    "plan", aprende=False, pregunta=False, guarda=False, evoluciona=False, corrige=True,
    shell=False, umbral=None, turnos_evolve=0,
    resumen="no toca nada: dice lo que haría",
    summary="touches nothing: tells you what it would do",
)
LECTURA = Modo(
    "read-only", aprende=False, pregunta=False, guarda=False, evoluciona=False, corrige=False,
    shell=False, umbral=None, turnos_evolve=0,
    resumen="solo hablar: ni escribe ni ejecuta",
    summary="just talks: no writing, no running",
)
BYPASS = Modo(
    "bypass", aprende=True, pregunta=False, guarda=True, evoluciona=True, corrige=True,
    shell=True, umbral=12, turnos_evolve=1,
    resumen="sin preguntas y sin umbral: aplica todo lo que calcula",
    summary="no questions, no threshold: applies everything it computes",
)

MODOS = {m.nombre: m for m in (AUTO, PREGUNTAR, PLAN, LECTURA, BYPASS)}
ALIAS = {"readonly": "read-only", "yolo": "bypass"}


def resolver(nombre: str) -> Modo:
    clave = (nombre or "").strip().lower().lstrip("/")
    clave = ALIAS.get(clave, clave)

    if clave not in MODOS:
        raise KeyError(nombre)

    return MODOS[clave]


# ---------------------------------------------------------------------- #
# persist the mode across sessions
# ---------------------------------------------------------------------- #
def leer_ajustes(ruta: Path | None = None) -> dict:
    ruta = ruta or AJUSTES

    try:
        return json.loads(ruta.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def guardar_ajustes(datos: dict, ruta: Path | None = None) -> None:
    ruta = ruta or AJUSTES
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(datos, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def modo_guardado(ruta: Path | None = None) -> Modo:
    nombre = leer_ajustes(ruta).get("mode", "auto")

    try:
        return resolver(nombre)
    except KeyError:
        return AUTO


def recordar(modo: Modo, ruta: Path | None = None) -> None:
    datos = leer_ajustes(ruta)
    datos["mode"] = modo.nombre
    guardar_ajustes(datos, ruta)
