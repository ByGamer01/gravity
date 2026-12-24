"""Reminders and timers: the useful part of a desk companion.

A 660 k parameter model cannot follow commands reliably, so this does not go
through the network: it is a set of fixed Spanish rules checked before calling
the model. If the sentence does not match, it goes to the model as usual.

    recuérdame en 10 minutos que saque la ropa
    recuérdame sacar la ropa en 2 horas
    temporizador de 5 minutos  ·  pon un temporizador de 30 segundos
    avísame a las 18:30 de llamar a Ana
    qué tengo pendiente  ·  borra los recordatorios

Stored in `~/.gravity/tareas.json` (`$GRAVITY_HOME` to relocate it): a
reminder survives closing the session and, if it came due while the program was
off, fires as soon as it is reopened. In read-only mode none is set or cleared.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

RUTA = Path(os.environ.get("GRAVITY_HOME", Path.home() / ".gravity")) / "tareas.json"
SOLO_LECTURA = "en modo lectura no toco los recordatorios; /mode auto para permitirlo."

UNIDADES = {"s": 1, "seg": 1, "segundo": 1, "segundos": 1,
            "m": 60, "min": 60, "minuto": 60, "minutos": 60,
            "h": 3600, "hora": 3600, "horas": 3600}
NUMEROS = {"un": 1, "una": 1, "uno": 1, "dos": 2, "tres": 3, "cuatro": 4, "cinco": 5,
           "seis": 6, "siete": 7, "ocho": 8, "nueve": 9, "diez": 10, "quince": 15,
           "veinte": 20, "treinta": 30, "media": 0.5}

_N = r"(\d+(?:[.,]\d+)?|" + "|".join(NUMEROS) + r")"
_U = r"(segundos?|seg|s|minutos?|min|m|horas?|h)"
_EN = re.compile(rf"\ben\s+{_N}\s*{_U}\b", re.I)
_A_LAS = re.compile(r"\ba\s+las?\s+(\d{1,2})(?:[:.h](\d{2}))?\b", re.I)
_RECORDAR = re.compile(r"^\s*(?:por favor,?\s*)?(recu[eé]rdame|av[ií]same|recordatorio)\b", re.I)
_TEMPORIZADOR = re.compile(r"\btemporizador\s+de\s+" + _N + r"\s*" + _U + r"\b", re.I)
_LISTAR = re.compile(r"^\s*(qu[eé] tengo pendiente|recordatorios|mis recordatorios|pendientes)"
                     r"\s*\??\s*$", re.I)
_BORRAR = re.compile(r"^\s*(borra|quita|cancela)\s+(los\s+|mis\s+)?"
                     r"(recordatorios|temporizadores|pendientes)\s*$", re.I)


def _numero(texto: str) -> float:
    texto = texto.lower()
    return float(NUMEROS[texto]) if texto in NUMEROS else float(texto.replace(",", "."))


def _limpiar(texto: str) -> str:
    texto = re.sub(r"^\s*(que|de|a)\s+", "", texto.strip(" ,.;:"), flags=re.I)
    return texto.strip(" ,.;:") or "lo que me pediste"


def interpretar(texto: str, ahora: float | None = None) -> dict | None:
    """Turn a sentence into a command, or None if it is not for the agenda.

    Returns {"accion": "nueva", "cuando": epoch, "que": str} or
    {"accion": "listar"} or {"accion": "borrar"}.
    """
    ahora = time.time() if ahora is None else ahora

    if _LISTAR.match(texto):
        return {"accion": "listar"}

    if _BORRAR.match(texto):
        return {"accion": "borrar"}

    m = _TEMPORIZADOR.search(texto)

    if m:
        segundos = _numero(m.group(1)) * UNIDADES[m.group(2).lower()]
        return {"accion": "nueva", "cuando": ahora + segundos,
                "que": f"temporizador de {m.group(1)} {m.group(2)}"}

    if not _RECORDAR.match(texto):
        return None

    resto = _RECORDAR.sub("", texto, count=1)
    m = _EN.search(resto)

    if m:
        cuando = ahora + _numero(m.group(1)) * UNIDADES[m.group(2).lower()]
    else:
        m = _A_LAS.search(resto)

        if not m:
            return None

        hora, minuto = int(m.group(1)), int(m.group(2) or 0)

        if hora > 23 or minuto > 59:
            return None

        base = datetime.fromtimestamp(ahora)
        objetivo = base.replace(hour=hora, minute=minuto, second=0, microsecond=0)

        if objetivo.timestamp() <= ahora:
            objetivo += timedelta(days=1)  # «a las 8» said at 9 means tomorrow

        cuando = objetivo.timestamp()

    que = _limpiar(resto[:m.start()] + " " + resto[m.end():])
    return {"accion": "nueva", "cuando": cuando, "que": que}


def _cuanto(segundos: float) -> str:
    segundos = max(0, round(segundos))

    if segundos < 60:
        return f"{segundos} s"

    if segundos < 3600:
        return f"{segundos // 60} min"

    return f"{segundos // 3600} h {segundos % 3600 // 60:02d} min"


class Agenda:
    """Reminders on disk, behind a lock: both the clock thread and the session read them."""

    def __init__(self, ruta: Path | str | None = None):
        self.ruta = Path(ruta) if ruta else RUTA
        self.candado = threading.Lock()

    def _leer(self) -> list[dict]:
        try:
            return json.loads(self.ruta.read_text("utf-8"))
        except (OSError, ValueError):
            return []

    def _escribir(self, tareas: list[dict]) -> None:
        self.ruta.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.ruta.with_suffix(".tmp")
        tmp.write_text(json.dumps(tareas, ensure_ascii=False, indent=1), "utf-8")
        tmp.replace(self.ruta)  # atomic: an interruption never leaves a half-written file

    def pendientes(self) -> list[dict]:
        with self.candado:
            return sorted(self._leer(), key=lambda t: t["cuando"])

    def nueva(self, que: str, cuando: float) -> dict:
        with self.candado:
            tareas = self._leer()
            tarea = {"que": que, "cuando": cuando}
            tareas.append(tarea)
            self._escribir(tareas)
            return tarea

    def borrar(self) -> int:
        with self.candado:
            n = len(self._leer())
            self._escribir([])
            return n

    def vencidas(self, ahora: float | None = None) -> list[dict]:
        """Remove and return the reminders that are due."""
        ahora = time.time() if ahora is None else ahora

        with self.candado:
            tareas = self._leer()
            hechas = [t for t in tareas if t["cuando"] <= ahora]

            if hechas:
                self._escribir([t for t in tareas if t["cuando"] > ahora])

            return hechas

    def atender(self, texto: str, ahora: float | None = None, escribir: bool = True) -> str | None:
        """If the sentence is for the agenda, carry it out and return the reply.

        With `escribir=False` (read-only mode) it still lists what is pending, but
        setting or clearing reminders gets SOLO_LECTURA instead.
        """
        ahora = time.time() if ahora is None else ahora
        orden = interpretar(texto, ahora)

        if orden is None:
            return None

        if orden["accion"] == "listar":
            tareas = self.pendientes()

            if not tareas:
                return "no tienes nada pendiente"

            return "\n".join(f"- en {_cuanto(t['cuando'] - ahora)}: {t['que']}" for t in tareas)

        if not escribir:
            return SOLO_LECTURA

        if orden["accion"] == "borrar":
            return f"borrados {self.borrar()} recordatorios"

        self.nueva(orden["que"], orden["cuando"])
        hora = datetime.fromtimestamp(orden["cuando"]).strftime("%H:%M")
        return (f"hecho: te aviso a las {hora} (en {_cuanto(orden['cuando'] - ahora)}): "
                f"{orden['que']}")


class Reloj:
    """A thread that polls the agenda every second and passes due reminders to `avisar`."""

    def __init__(self, agenda: Agenda, avisar, cada: float = 1.0):
        self.agenda, self.avisar, self.cada = agenda, avisar, cada
        self._parar = threading.Event()
        self._hilo = threading.Thread(target=self._bucle, daemon=True)
        self._hilo.start()

    def _bucle(self) -> None:
        while not self._parar.wait(self.cada):
            for tarea in self.agenda.vencidas():
                self.avisar(f"⏰ {tarea['que']}")

    def parar(self) -> None:
        self._parar.set()
        self._hilo.join(timeout=2)
