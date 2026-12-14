"""Los modos de la CLI: cuánto hace Gravity sin preguntarte.

No son etiquetas: cada modo cambia lo que el autopiloto puede tocar (aprender,
guardar el checkpoint, lanzar la automejora) y si se te pregunta antes.

- `auto` (por defecto): aprende de lo que cuentas, guarda lo que pasa el examen
  y deja una ronda de automejora al salir. Sin preguntas.
- `preguntar`: lo mismo, pero cada escritura pide un sí.
- `plan`: no toca nada. Dice lo que haría (cuánto material hay, qué corregiría,
  qué guardaría) y sigue conversando.
- `lectura`: no escribe ni ejecuta; solo habla.
- `bypass`: sin preguntas y sin umbral: aprende con cada mensaje, guarda en
  cuanto el examen acepta y lanza la automejora al cerrar aunque haya un turno.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

AJUSTES = Path(os.environ.get("GRAVITY_HOME", Path.home() / ".gravity")) / "ajustes.json"


@dataclass(frozen=True)
class Modo:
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
    en: str = ""          # el nombre en inglés
    summary: str = ""     # el resumen en inglés

    @property
    def etiqueta(self) -> str:
        from .idioma import t

        return t(self.nombre, self.en or self.nombre)

    @property
    def descripcion(self) -> str:
        from .idioma import t

        return t(self.resumen, self.summary or self.resumen)


AUTO = Modo(
    "auto", aprende=True, pregunta=False, guarda=True, evoluciona=True, corrige=True,
    shell=True, umbral=None, turnos_evolve=4,
    resumen="aprende, guarda lo que pasa el examen y se mejora al salir",
    en="auto", summary="learns, keeps what passes the test and improves itself on exit",
)
PREGUNTAR = Modo(
    "preguntar", aprende=True, pregunta=True, guarda=True, evoluciona=False, corrige=True,
    shell=True, umbral=None, turnos_evolve=4,
    resumen="igual que auto, pero pregunta antes de escribir o ejecutar",
    en="ask", summary="like auto, but asks before writing or running anything",
)
PLAN = Modo(
    "plan", aprende=False, pregunta=False, guarda=False, evoluciona=False, corrige=True,
    shell=False, umbral=None, turnos_evolve=0,
    resumen="no toca nada: dice lo que haría",
    en="plan", summary="touches nothing: tells you what it would do",
)
LECTURA = Modo(
    "lectura", aprende=False, pregunta=False, guarda=False, evoluciona=False, corrige=False,
    shell=False, umbral=None, turnos_evolve=0,
    resumen="solo hablar: ni escribe ni ejecuta",
    en="read-only", summary="just talks: no writing, no running",
)
BYPASS = Modo(
    "bypass", aprende=True, pregunta=False, guarda=True, evoluciona=True, corrige=True,
    shell=True, umbral=12, turnos_evolve=1,
    resumen="sin preguntas y sin umbral: aplica todo lo que calcula",
    en="bypass", summary="no questions, no threshold: applies everything it computes",
)

MODOS = {m.nombre: m for m in (AUTO, PREGUNTAR, PLAN, LECTURA, BYPASS)}
ALIAS = {"ask": "preguntar", "pregunta": "preguntar", "readonly": "lectura",
         "read-only": "lectura", "solo-lectura": "lectura", "yolo": "bypass",
         "planificar": "plan"}


def resolver(nombre: str) -> Modo:
    clave = (nombre or "").strip().lower().lstrip("/")
    clave = ALIAS.get(clave, clave)
    if clave not in MODOS:
        raise KeyError(nombre)
    return MODOS[clave]


# ---------------------------------------------------------------------- #
# que el modo sobreviva a la sesión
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
    nombre = leer_ajustes(ruta).get("modo", "auto")
    try:
        return resolver(nombre)
    except KeyError:
        return AUTO


def recordar(modo: Modo, ruta: Path | None = None) -> None:
    datos = leer_ajustes(ruta)
    datos["modo"] = modo.nombre
    guardar_ajustes(datos, ruta)
