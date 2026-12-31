"""The CLI: `gravity` with no arguments opens an interactive session.

Everything the model does from here (chatting, learning from a file, recording
a correction, running a self-improvement round) uses the same components and
the same forgetting guard as the subcommands; this is an entry point, not a
different model.
"""

from __future__ import annotations

import argparse
import io
import os
import re
import shlex
import sys
import time
from pathlib import Path

from . import model as M
from .backend import xp
from .autopiloto import extraer_rutas, limpiar_correccion, parece_correccion
from .modos import MODOS
from .recuerdos import SOLO_LECTURA
from .data import read_bytes
from .cuant import aplicar, tipo_pedido
from .io import describe, load, resolve_weights, save
from .sample import BOT_MARK, USER_MARK
from .tareas import interpretar
from .tokenizer import decode, encode
from .idioma import t

AYUDA_ES = """comandos

  /help                      esto
  /model                     qué hay cargado (pesos, parámetros, medidas)
  /params                    ver los ajustes; /params temperature 0.6 para cambiarlos
  /learn <ruta> [--steps N] [--batch N]
                             aprender un fichero o carpeta, con el examen de olvido
  /save                      escribir en disco lo aprendido (solo si el examen lo aceptó)
  /fix <pregunta> --right "<respuesta>" [--wrong "<lo que dijo>"]
                             apuntar un fallo y la respuesta correcta
  /evolve                    una ronda de automejora (`gravity evolve`), con su examen
  /stats                     enseñar u ocultar el pie con bytes/s
  /clear                     borrar la pantalla
  /exit                      terminar (o Ctrl-D)

Recordatorios, sin comandos: «recuérdame en 10 minutos que…», «temporizador de
5 minutos», «avísame a las 18:30 de…», «qué tengo pendiente», «borra los recordatorios».

Lo demás que no empieza por "/" se le manda al modelo."""

AYUDA_EN = """commands

  /help                      this
  /model                     what's loaded (weights, parameters, scores)
  /params                    show the settings; /params temperature 0.6 to change them
  /learn <path> [--steps N] [--batch N]
                             learn a file or folder, with the forgetting test
  /save                      write what it learned to disk (only if the test accepted it)
  /fix <question> --right "<answer>" [--wrong "<what it said>"]
                             note a mistake and the right answer
  /evolve                    one self-improvement round (`gravity evolve`), with its test
  /stats                     show or hide the bytes/s footer
  /clear                     clear the screen
  /exit                      quit (or Ctrl-D)

Anything that doesn't start with "/" goes to the model."""

SALIR = {"quit", "q", "exit"}
INTERACTIVO = "interactivo"


def _color(codigo: str, texto: str, activo: bool) -> str:
    return f"\x1b[{codigo}m{texto}\x1b[0m" if activo else texto


NO_LO_SE = "no lo sé. si me dices la respuesta, me la guardo."
# Bits/byte the question must contribute to the answer for it not to count as filler.
UMBRAL_SABE = 0.3
_INTERROGATIVAS = re.compile(
    r"^[¿\s]*(qu[eé]|qui[eé]n|cu[aá]l|cu[aá]nt|c[oó]mo|d[oó]nde|cu[aá]ndo|"
    r"por qu[eé]|what|who|which|how|where|when|why)\b",
    re.I,
)
_CHARLA = re.compile(
    r"^[¿\s]*(qu[eé] tal|c[oó]mo est[aá]s|c[oó]mo te va|qui[eé]n eres|qu[eé] eres|"
    r"qu[eé] (puedes|sabes) hacer|qu[eé] haces|how are you|who are you)\b",
    re.I,
)


def parece_pregunta(texto: str) -> bool:
    """A real question (not «¿qué tal?»): those may be answered with «no lo sé»."""
    t = (texto or "").strip()
    return bool(t) and not _CHARLA.match(t) and ("?" in t or bool(_INTERROGATIVAS.match(t)))


def _limpia(texto: str) -> str:
    """Cut at the turn marker the model sometimes repeats, whole or partial."""
    cortes = [i for i in (texto.find(USER_MARK), texto.find(BOT_MARK)) if i >= 0]

    if cortes:
        return texto[: min(cortes)]

    for marca in (USER_MARK, BOT_MARK):
        for k in range(len(marca) - 1, 0, -1):
            if texto.endswith(marca[:k]):
                return texto[: -k]

    return texto


class Sesion:
    """A conversation with the checkpoint: learns, corrects and self-improves."""

    def __init__(self, weights=None, out=None, err=None, temperature=0.7, top_k=40,
                 max_tokens=200, seed=None, stats=True, color=None,
                 auto=True, hilo=True, umbral=None, pasos=None, evolve_al_salir=True,
                 modo=None, preguntable=False, plano=False, alarmas_en_cola=False):
        self.weights = str(resolve_weights(weights))
        self._cargar()
        self.out = out if out is not None else sys.stdout
        self.err = err if err is not None else sys.stderr
        self.temperature = temperature
        self.top_k = top_k
        self.max_tokens = max_tokens
        self.seed = seed
        self.stats = False if plano else stats
        self.plano = plano
        self.pendiente = False
        self.color = False if plano else (
            (bool(sys.stdout.isatty()) and not os.environ.get("NO_COLOR"))
            if color is None
            else color
        )
        from .modos import AUTO, resolver

        # _esperando: the question it answered with «no lo sé»;
        # memoria: turns of this conversation, (user, Gravity).
        self.modo = resolver(modo) if isinstance(modo, str) else (modo or AUTO)
        self.preguntable = preguntable
        self._ultima_pregunta = ""
        self._esperando = ""
        self.umbral_sabe = UMBRAL_SABE
        self._ultima_respuesta = ""
        self.memoria: list[tuple[str, str]] = []
        self._avisos: list[str] = []
        self.auto = None

        if auto:
            from .autopiloto import PASOS_AUTO, UMBRAL_BYTES, Autopiloto

            self.auto = Autopiloto(
                self,
                umbral=UMBRAL_BYTES if umbral is None else umbral,
                pasos=PASOS_AUTO if pasos is None else pasos,
                hilo=hilo, evolve_al_salir=evolve_al_salir, avisar=self._aviso,
                modo=self.modo, confirmar=self._confirmar,
            )

        # Reminders and timers: fixed rules, not the model (see tareas.py).
        from .tareas import Agenda, Reloj

        self.alarmas_en_cola = alarmas_en_cola
        self.alarmas: list[str] = []
        self.agenda = Agenda()
        self.reloj = Reloj(self.agenda, self._alarma)
        # Known user facts and past corrections, applied instantly (see recuerdos.py).
        from .recuerdos import Recuerdos

        self.recuerdos = Recuerdos()
        # MCP servers from ~/.gravity/mcp.json, started on first use (see mcp.py).
        from .mcp import Conexiones

        self.conexiones = Conexiones()

    # ------------------------------------------------------------------ #
    # autonomous behavior
    # ------------------------------------------------------------------ #
    def _alarma(self, texto: str) -> None:
        """A reminder comes due: printed immediately in the terminal; queued in the web window."""
        if self.alarmas_en_cola:
            self.alarmas.append(texto)
        else:
            self.echo(("\a" if self.color else "") + f"\n{texto}")

    def _aviso(self, texto: str) -> None:
        """Autopilot notices are printed at the start of the next turn."""
        self._avisos.append(texto)

        if self.auto is not None and not self.auto.hilo:
            self._volcar_avisos()

    def _volcar_avisos(self) -> None:
        if not self._avisos:
            return

        pendientes, self._avisos = self._avisos, []

        for texto in pendientes:
            self.echo(self._tenue(f"· {texto}"))

    def _confirmar(self, texto: str) -> bool:
        # Without a terminal nothing is asked: the safe answer is no.
        if not self.preguntable:
            return False

        try:
            respuesta = input(f"{texto} {t('[s/N]', '[y/N]')} ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            self.echo()
            return False

        return respuesta in ("s", "si", "sí", "y", "yes")

    def cambiar_modo(self, nombre: str) -> str:
        from .modos import MODOS, recordar, resolver

        if not nombre:
            actual = self.modo
            lineas = [t(f"modo {actual.etiqueta}: {actual.descripcion}",
                        f"{actual.etiqueta} mode: {actual.descripcion}"), ""]

            for clave, modo in MODOS.items():
                marca = "→" if clave == actual.nombre else " "
                lineas.append(f" {marca} {modo.etiqueta:<10} {modo.descripcion}")

            self.echo("\n".join(lineas))
            return actual.nombre

        try:
            nuevo = resolver(nombre)
        except KeyError:
            self.echo(t(f"no conozco el modo «{nombre}»: están {', '.join(MODOS)}",
                        f"no mode called “{nombre}”: there are "
                        f"{', '.join(m.etiqueta for m in MODOS.values())}"))
            return self.modo.nombre

        self.modo = nuevo

        if self.auto is not None:
            self.auto.modo = nuevo

            if nuevo.umbral is not None:
                self.auto.umbral = nuevo.umbral

        try:
            recordar(nuevo)
        except OSError:
            pass

        self.echo(t(f"modo {nuevo.etiqueta}: {nuevo.descripcion}",
                    f"{nuevo.etiqueta} mode: {nuevo.descripcion}"))
        return nuevo.nombre

    # ------------------------------------------------------------------ #
    # rendering
    # ------------------------------------------------------------------ #
    def echo(self, texto: str = "", stream=None) -> None:
        stream = stream or self.out
        stream.write(texto + "\n")
        stream.flush()

    def banner(self) -> str:
        if self.plano:
            return ""

        from .logo import banner as logo

        return logo(self.weights, self.cfg, self.meta, self.modo.etiqueta,
                    self.modo.descripcion, color=self.color)

    def _tenue(self, texto: str) -> str:
        return f"\x1b[2m{texto}\x1b[0m" if self.color else texto

    # ------------------------------------------------------------------ #
    # chatting
    # ------------------------------------------------------------------ #
    def preguntar(self, mensaje: str) -> str:
        """One turn. Read-only mode (`corrige` off) reads memory and agenda, never writes them."""
        self._volcar_avisos()
        escribe = self.modo.corrige
        hecho = self.agenda.atender(mensaje, escribir=escribe)
        esperando, self._esperando = self._esperando, ""

        if (
            hecho is None
            and escribe
            and esperando
            and not parece_pregunta(mensaje)
            and not parece_correccion(mensaje)
            and self.recuerdos.atender(mensaje, escribir=escribe) is None
        ):
            # It said «no lo sé» and this is the answer: store it now (and in MEMORY.md).
            self.recuerdos.corregir(esperando, mensaje.strip())

            if self.auto is not None:
                self.auto.corregir(esperando, NO_LO_SE, mensaje.strip())

            hecho = f"gracias, me lo guardo: «{mensaje.strip()}». la próxima vez te lo digo."

        if hecho is None and self._ultima_pregunta and parece_correccion(mensaje):
            if escribe:
                # Learn from the mistake now: the same question will yield this next time.
                correcta = limpiar_correccion(mensaje)
                self.recuerdos.corregir(self._ultima_pregunta, correcta)
                self._ultima_pregunta = ""
                hecho = f"entendido: «{correcta}». la próxima vez lo diré así."
            else:  # keeps _ultima_pregunta, so the correction still works after a mode switch
                hecho = SOLO_LECTURA

        if hecho is None:
            hecho = self.recuerdos.atender(mensaje, escribir=escribe)

        if hecho is None:
            hecho = self._atajo(mensaje)

        if hecho is not None:
            self.echo(hecho)
            return hecho

        self._ultima_pregunta = mensaje.strip()
        # A question is generated silently: if the result is filler, reply «no lo sé».
        callado = parece_pregunta(mensaje)
        prompt = self._contexto() + f"{USER_MARK} {mensaje.strip()}\n{BOT_MARK} "
        ids = [int(i) for i in encode(prompt)]
        n = len(ids)
        mostrado = 0
        producidos = 0
        respondido = False
        t0 = time.perf_counter()

        for nxt in M.sample_stream(self.params, self.cfg, ids, self.max_tokens,
                                   self.temperature, self.top_k, self.seed):
            ids.append(nxt)
            producidos += 1
            generado = decode(ids[n:]).rstrip("\ufffd")
            visible = _limpia(generado)

            if len(visible) > mostrado and not callado:
                self.out.write(visible[mostrado:])
                self.out.flush()
                mostrado = len(visible)

            if USER_MARK in generado:
                respondido = True
                break

        respuesta = _limpia(decode(ids[n:]).rstrip("\ufffd")).strip()

        if callado:
            if not respuesta or self._aporta(ids[:n], respuesta) < self.umbral_sabe:
                if escribe:
                    respuesta, self._esperando = NO_LO_SE, mensaje.strip()
                else:  # read-only cannot keep the answer, so it does not ask for it
                    respuesta = "no lo sé."

            self.echo(respuesta)
        elif not respondido:
            self.echo()

        if self.stats:
            segundos = time.perf_counter() - t0
            por_segundo = producidos / max(segundos, 1e-9)
            pie = (f"  [{producidos} bytes {t('en', 'in')} {segundos:.1f} s"
                   f" | {por_segundo:.0f} B/s]")
            self.echo(self._tenue(pie))

        if not respuesta:
            self.echo(t("(no ha dicho nada; probad con /params temperatura 0.9)",
                        "(it said nothing; try /params temperature 0.9)"))

        self._ultima_respuesta = respuesta
        self.memoria.append((mensaje.strip(), respuesta))

        if self.auto is not None:
            self.auto.turnos += 1

        self._volcar_avisos()
        return respuesta

    def _contexto(self) -> str:
        """Sliding window: the most recent whole turns that fit in the context.

        The model only sees `ctx` bytes; room is left for the new question and the
        answer, and the oldest turns drop off. Trimming is per turn so none is cut in half.
        """
        sitio = self.cfg["ctx"] // 2
        trozos: list[str] = []

        for pregunta, respuesta in reversed(self.memoria):
            turno = f"{USER_MARK} {pregunta}\n{BOT_MARK} {respuesta}\n"
            sitio -= len(encode(turno))

            if sitio < 0:
                break

            trozos.append(turno)

        return "".join(reversed(trozos))

    def _aporta(self, prompt_ids: list[int], respuesta: str) -> float:
        """Bits/byte the question saves on the answer.

        ~0 means it would say the same without the question.
        """
        import math

        import numpy as onp

        resp = [int(i) for i in encode(respuesta)]
        vacio = [int(i) for i in encode(f"{USER_MARK} \n{BOT_MARK} ")]

        def bits(prefijo):
            seq = (prefijo + resp)[-(self.cfg["ctx"] + 1):]
            x, y = onp.array([seq[:-1]]), onp.array([seq[1:]])
            y[:, : max(len(seq) - 1 - len(resp), 0)] = -1
            loss, _, _ = M.forward(self.params, self.cfg, xp.asarray(x), xp.asarray(y),
                                   keep=False)
            return float(loss) / math.log(2)

        return bits(vacio) - bits(list(prompt_ids))

    def _atajo(self, mensaje: str) -> str | None:
        """«apaga la luz» → the MCP tool mapped in ~/.gravity/shortcuts.json."""
        from .mcp import atajo

        a = atajo(mensaje)

        if a is None:
            return None

        return self._llamar_mcp(
            a.get("server", ""), a.get("tool", ""), a.get("arguments", {})
        )

    def _llamar_mcp(self, servidor: str, herramienta: str, argumentos: dict) -> str:
        if not self.modo.corrige:  # read-only mode touches nothing external
            return "en modo lectura no uso herramientas"

        try:
            return self.conexiones.cliente(servidor).llamar(herramienta, argumentos)
        except Exception as exc:  # noqa: BLE001 - a broken MCP must not crash the session
            return f"no he podido usar {servidor}/{herramienta}: {exc}"

    def _mcp(self, resto: str) -> str:
        """/mcp · /mcp <servidor> · /mcp <servidor> <herramienta> {json}"""
        import json

        partes = resto.split(maxsplit=2)

        if not partes:
            nombres = list(self.conexiones.servidores())
            self.echo("MCP conectados: " + (", ".join(nombres) if nombres else
                      f"ninguno (ponlos en {self.conexiones.ruta})"))
            return "seguir"

        if len(partes) == 1:
            try:
                for h in self.conexiones.cliente(partes[0]).herramientas():
                    self.echo(f"  {h['name']}: {h.get('description', '')[:80]}")
            except Exception as exc:  # noqa: BLE001
                self.echo(f"no he podido abrir {partes[0]}: {exc}")

            return "seguir"

        try:
            argumentos = json.loads(partes[2]) if len(partes) > 2 else {}
        except ValueError:
            self.echo('los argumentos van en JSON: /mcp pc read_file {"path": "notas.txt"}')
            return "seguir"

        self.echo(self._llamar_mcp(partes[0], partes[1], argumentos))
        return "seguir"

    def cerrar(self) -> None:
        """Close the session: finish the running pass and leave self-improvement launched."""
        self.conexiones.cerrar()
        self.reloj.parar()

        if self.auto is not None:
            self.auto.cerrar()
            self._volcar_avisos()

    # ------------------------------------------------------------------ #
    # commands
    # ------------------------------------------------------------------ #
    def linea(self, texto: str) -> str:
        """Process one line. Returns "seguir" or "salir"."""
        texto = texto.strip()

        if not texto:
            return "seguir"

        if texto.startswith("!"):
            self._shell(texto[1:].strip())
            return "seguir"

        if not texto.startswith("/"):
            # A lone word naming a mode switches mode; anything else goes to the model.
            if texto.lower() in MODOS:
                self.cambiar_modo(texto.lower())
                return "seguir"

            if interpretar(texto) is not None:
                # A scheduling command is neither text to learn nor a correction.
                self.preguntar(texto)
                return "seguir"

            if self.auto is not None:
                # A user correction is the cleanest signal available: record it automatically.
                if self._ultima_pregunta and parece_correccion(texto):
                    self.auto.corregir(self._ultima_pregunta, self._ultima_respuesta,
                                       limpiar_correccion(texto))

                self.auto.apuntar(texto)

                for ruta in extraer_rutas(texto):
                    try:
                        self.auto.apuntar_material(read_bytes([ruta]))
                        self._aviso(t(f"me quedo con {ruta}", f"keeping {ruta}"))
                    except OSError:
                        pass

            self.preguntar(texto)
            return "seguir"

        orden, _, resto = texto.partition(" ")
        orden = orden.lower()
        resto = resto.strip()

        if orden.lstrip("/") in SALIR:
            return "salir"

        if orden in ("/help", "/?"):
            self.echo(t(AYUDA_ES, AYUDA_EN))
            return "seguir"

        if orden in ("/model", "/info"):
            self.echo(f"{self.weights}\n  {describe(self.cfg)}")

            for clave in ("val_bpb", "corpus_bytes", "learn_steps", "correcciones"):
                if clave in self.meta:
                    self.echo(f"  {clave}: {self.meta[clave]}")

            if self.auto is not None and self.auto.plan_bytes:
                self.echo(t(f"  en plan habría aprendido: {self.auto.plan_bytes/1024:.1f} kB",
                            f"  in plan it would have learned: {self.auto.plan_bytes/1024:.1f} kB"))

            if self.pendiente:
                self.echo(t("  (hay aprendizaje sin guardar: /save)",
                            "  (there is unsaved learning: /save)"))

            return "seguir"

        if orden == "/params":
            return self._parametros(resto)

        # read-only (`corrige` off) writes nothing, not even when asked to
        if orden in ("/learn", "/save", "/fix", "/evolve") and not self.modo.corrige:
            self.echo(t(f"en modo lectura no hago {orden}; /mode auto para permitirlo",
                        f"read-only mode doesn't do {orden}; /mode auto to allow it"))
            return "seguir"

        if orden == "/learn":
            return self._aprender(resto)

        if orden == "/save":
            return self._guardar()

        if orden == "/fix":
            return self._corregir(resto)

        if orden == "/evolve":
            return self._mejorar(resto)

        if orden == "/mode":
            self.cambiar_modo(resto.split()[0] if resto else "")
            return "seguir"

        if orden.lstrip("/") in ("auto", "plan", "bypass", "read-only", "ask"):
            self.cambiar_modo(orden.lstrip("/"))
            return "seguir"

        if orden == "/mcp":
            return self._mcp(resto)

        if orden in ("/stats",):
            self.stats = not self.stats
            self.echo(f"stats: {t('sí', 'on') if self.stats else t('no', 'off')}")
            return "seguir"

        if orden == "/clear":
            self.memoria = []   # reset the model's context too
            self.out.write("\x1b[2J\x1b[H" if self.color else "\n" * 40)
            self.out.flush()
            return "seguir"

        self.echo(t(f"no conozco «{orden}»; /help para la lista",
                    f"unknown command “{orden}”; /help for the list"))
        return "seguir"

    def _shell(self, comando: str) -> str:
        if not comando:
            self.echo(t("uso: !comando (lo ejecuta tu shell; el modelo no lo toca)",
                        "usage: !command (your shell runs it; the model never touches it)"))
            return "seguir"

        if not self.modo.shell:
            self.echo(t(f"el modo {self.modo.etiqueta} no ejecuta comandos; "
                        "/mode auto para permitirlo",
                        f"{self.modo.etiqueta} mode doesn't run commands; /mode auto to allow it"))
            return "seguir"

        if (
            self.modo.pregunta
            and not self._confirmar(t(f"¿Ejecuto «{comando}»?", f"Run “{comando}”?"))
        ):
            self.echo(t("no ejecutado", "not run"))
            return "seguir"

        import subprocess

        try:
            hecho = subprocess.run(comando, shell=True, capture_output=True, text=True,
                                   timeout=120)
        except subprocess.TimeoutExpired:
            self.echo(t("se ha pasado de 120 s y lo he cortado",
                        "it went past 120 s and I stopped it"))
            return "seguir"
        except OSError as exc:
            self.echo(t(f"no he podido ejecutarlo: {exc}", f"couldn't run it: {exc}"))
            return "seguir"

        salida = ((hecho.stdout or "") + (hecho.stderr or "")).rstrip()
        lineas = salida.splitlines()

        for linea in lineas[:40]:
            self.echo(linea)

        if len(lineas) > 40:
            self.echo(self._tenue(t(f"… {len(lineas) - 40} líneas más",
                                    f"… {len(lineas) - 40} more lines")))

        if hecho.returncode:
            self.echo(self._tenue(t(f"[código {hecho.returncode}]",
                                    f"[exit code {hecho.returncode}]")))

        return "seguir"

    def _parametros(self, resto: str) -> str:
        if not resto:
            self.echo(f"{t('temperatura', 'temperature')} {self.temperature} · "
                      f"top_k {self.top_k} · "
                      f"tokens {self.max_tokens} · seed {self.seed} · "
                      f"stats {t('sí', 'on') if self.stats else t('no', 'off')}")
            return "seguir"

        partes = resto.split()
        nombre = partes[0].lower()
        valor = partes[1] if len(partes) > 1 else None

        if valor is None:
            self.echo(t("uso: /params temperature 0.6", "usage: /params temperature 0.6"))
            return "seguir"

        try:
            if nombre == "temperature":
                self.temperature = max(0.05, min(2.0, float(valor)))
            elif nombre in ("top_k", "topk"):
                self.top_k = max(1, int(valor))
            elif nombre in ("tokens", "max_tokens"):
                self.max_tokens = max(8, int(valor))
            elif nombre == "seed":
                self.seed = int(valor)
            else:
                self.echo(t(f"no sé qué es «{nombre}»", f"don't know what “{nombre}” is"))
                return "seguir"
        except ValueError:
            self.echo(t(f"«{valor}» no es un número", f"“{valor}” is not a number"))
            return "seguir"

        self.echo(f"{nombre} = {valor}")
        return "seguir"

    def _aprender(self, resto: str) -> str:
        partes = shlex.split(resto) if resto else []
        pasos = 200
        lote = 8
        rutas = []
        i = 0

        while i < len(partes):
            if partes[i] == "--steps" and i + 1 < len(partes):
                pasos = int(partes[i + 1])
                i += 2
                continue

            if partes[i] == "--batch" and i + 1 < len(partes):
                lote = int(partes[i + 1])
                i += 2
                continue

            rutas.append(partes[i])
            i += 1

        if not rutas:
            self.echo(t("uso: /learn <fichero o carpeta> [--steps N] [--batch N]",
                        "usage: /learn <file or folder> [--steps N] [--batch N]"))
            return "seguir"

        raw = read_bytes(rutas)

        if len(raw) < 1200:
            self.echo(t(f"«{rutas[0]}» da {len(raw)} bytes: "
                        "hacen falta ~2 kB para poder examinarlo",
                        f"“{rutas[0]}” has {len(raw)} bytes: the test needs ~2 kB"))
            return "seguir"

        replay = read_bytes("data/mixto") or read_bytes("data/seed") or b""
        from .learn import aprender

        self.echo(t(f"aprendiendo {len(raw)/1024:.1f} kB, {pasos} pasos…",
                    f"learning {len(raw)/1024:.1f} kB, {pasos} steps…"))

        # Float weights: unsaved learning, else the loaded ones if not int8 (GPU), else the file.
        base = self.flotantes or (self.params if tipo_pedido() is None else load(self.weights)[0])

        try:
            params, cfg, veredicto = aprender(
                base, self.cfg, raw, replay,
                steps=pasos, lr=1e-4, batch=lote, ratio=0.2, tolerance=0.05,
            )
        except SystemExit as exc:  # material too small for the exam
            self.echo(str(exc))
            return "seguir"

        antes, despues = veredicto["before"], veredicto["after"]
        self.echo(f"  {t('examen: nuevo', 'test: new')} "
                  f"{antes['new_bpb']:.3f} → {despues['new_bpb']:.3f} bpb | "
                  f"{t('repaso', 'review')} "
                  f"{antes['replay_bpb']:.3f} → {despues['replay_bpb']:.3f} "
                  f"({despues['replay_bpb'] - antes['replay_bpb']:+.3f})")

        if veredicto["accepted"]:
            self.flotantes, self.cfg = params, cfg
            self.params = aplicar(dict(params))
            self.pendiente = True
            self.echo(t("  aceptado: está en memoria; /save lo escribe en el checkpoint",
                        "  accepted: it's in memory; /save writes it to the checkpoint"))
        else:
            self.echo(t("  rechazado: los pesos se quedan como estaban",
                        "  rejected: the weights stay as they were"))

        return "seguir"

    def _cargar(self):
        """Inference weights, int8/int4 if GRAVITY_QUANT requests it.

        Learning re-reads the float weights.
        """
        # flotantes: unsaved learned weights, in float.
        self.params, self.cfg, self.meta = load(self.weights, cuant=tipo_pedido())
        self.flotantes = None

    def _guardar(self) -> str:
        if not self.pendiente:
            self.echo(t("no hay nada nuevo que guardar", "nothing new to save"))
            return "seguir"

        save(self.weights, self.flotantes, self.cfg, meta=self.meta)
        self.pendiente = False
        self.echo(t(f"guardado en {self.weights}", f"saved to {self.weights}"))
        return "seguir"

    def _corregir(self, resto: str) -> str:
        partes = shlex.split(resto) if resto else []

        if not partes or "--right" not in partes:
            self.echo(t('uso: /fix quién eres --right "soy Gravity" [--wrong "lo que dijo"]',
                        'usage: /fix who are you --right "I am Gravity" [--wrong "what it said"]'))
            return "seguir"

        bien = (
            partes[partes.index("--right") + 1]
            if partes.index("--right") + 1 < len(partes)
            else ""
        )
        mal = (
            partes[partes.index("--wrong") + 1]
            if "--wrong" in partes and partes.index("--wrong") + 1 < len(partes)
            else ""
        )
        pregunta = " ".join(p for p in partes[: partes.index("--right")] if p != "--wrong")

        if not pregunta or not bien:
            self.echo(t("faltan la pregunta o la respuesta buena",
                        "the question or the right answer is missing"))
            return "seguir"

        from .corregir import apuntar

        apuntar(pregunta, mal, bien)
        self.echo(t(f"apuntado: «{pregunta}» → «{bien}»",
                    f"noted: “{pregunta}” → “{bien}”"))
        self.echo(t("  está en data/chat/correcciones.txt y entra en el próximo /learn",
                    "  it's in data/chat/correcciones.txt and goes into the next /learn"))
        return "seguir"

    def _mejorar(self, resto: str) -> str:
        pasos = 40
        partes = resto.split()

        if len(partes) >= 2 and partes[0] in ("--steps", "--steps"):
            pasos = max(5, int(partes[1]))

        from .evolve import main as evolve_main

        self.echo(t(f"una ronda de automejora ({pasos} pasos), con su examen…",
                    f"one self-improvement round ({pasos} steps), with its test…"))
        codigo = evolve_main([
            "--weights", self.weights, "--rounds", "1", "--steps", str(pasos),
            "--lr", "1e-4", "--replace",
            "--log", str(Path(self.weights).parent / "evolve-log.jsonl"),
        ])

        if codigo == 0:
            self._cargar()
            self.echo(t(f"ronda aceptada y guardada en {self.weights}",
                        f"round accepted and saved to {self.weights}"))
        else:
            self._cargar()
            self.echo(t("ronda rechazada: los pesos no se tocan",
                        "round rejected: the weights are untouched"))

        return "seguir"


# ---------------------------------------------------------------------- #
# interactive loop
# ---------------------------------------------------------------------- #
def _historial(activar: bool = True):
    try:
        import readline
    except ImportError:  # on Windows without pyreadline
        return None

    if not activar:
        return readline

    ruta = Path(os.environ.get("GRAVITY_HOME", Path.home() / ".gravity")) / "historial"

    try:
        ruta.parent.mkdir(parents=True, exist_ok=True)
        readline.read_history_file(ruta)
    except OSError:
        pass

    readline.set_history_length(1000)
    return readline


def _guardar_historial(readline) -> None:
    if readline is None:
        return

    ruta = Path(os.environ.get("GRAVITY_HOME", Path.home() / ".gravity")) / "historial"

    try:
        readline.write_history_file(ruta)
    except OSError:
        pass


def run(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="gravity cli", description="interactive Gravity session")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-k", dest="top_k", type=int, default=40)
    ap.add_argument("--max-tokens", dest="max_tokens", type=int, default=200)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--no-stats", dest="stats", action="store_false")
    ap.add_argument("--input", dest="entrada", default=None,
                    help="read lines from this file instead of the keyboard")
    ap.add_argument("--no-auto", dest="auto", action="store_false",
                    help="no automatic learning or correcting (plain CLI)")
    ap.add_argument("--auto-steps", dest="auto_pasos", type=int, default=120,
                    help="steps per automatic learning pass")
    ap.add_argument("--auto-threshold", dest="auto_umbral", type=int, default=1500,
                    help="bytes of user input before attempting to learn")
    ap.add_argument("--no-evolve", dest="evolve_al_salir", action="store_false",
                    help="do not launch an evolve round on exit")
    ap.add_argument("--mode", dest="modo", default=None,
                    help="auto (default), preguntar, plan, lectura or bypass")
    ap.add_argument("-p", "--plain", dest="plano", action="store_true",
                    help="plain output: no banner, colors or decorations (Raspberry Pi, SSH)")
    args = ap.parse_args(argv)
    entrada = None

    if args.entrada:
        entrada = io.StringIO(Path(args.entrada).read_text(encoding="utf-8"))
    elif not sys.stdin.isatty():
        entrada = sys.stdin

    from .idioma import cargar
    from .modos import modo_guardado, resolver

    cargar()

    if args.modo:
        try:
            modo = resolver(args.modo)
        except KeyError:
            print(t(f"no conozco el modo «{args.modo}»", f"no mode called “{args.modo}”"),
                  flush=True)
            return 2
    else:
        modo = modo_guardado()

    sesion = Sesion(args.weights, temperature=args.temperature, top_k=args.top_k,
                    max_tokens=args.max_tokens, seed=args.seed, stats=args.stats,
                    auto=args.auto, pasos=args.auto_pasos, umbral=args.auto_umbral,
                    evolve_al_salir=args.evolve_al_salir, modo=modo,
                    preguntable=entrada is None, plano=args.plano)

    if sesion.banner():
        print(sesion.banner(), flush=True)

    # mudo: plain mode reading from a pipe, so no prompt and no echo of input, only
    # output (what a Raspberry Pi over SSH or a service needs).
    readline = _historial() if entrada is None else None
    color = sesion.color
    mudo = sesion.plano and entrada is not None

    if mudo:
        indicador = ""
    elif sesion.plano:
        indicador = "> "
    else:
        indicador = _color("1;36", "> ", color) if color else "> "

    corte_pendiente = False

    try:
        while True:
            try:
                linea = input(indicador) if entrada is None else entrada.readline()
            except KeyboardInterrupt:
                # Two Ctrl+C in a row exit; the first only clears the line.
                if corte_pendiente:
                    if entrada is None:
                        print()

                    return 0

                corte_pendiente = True

                if entrada is None:
                    print()
                    print(t("  Ctrl+C otra vez para salir", "  Ctrl+C again to exit"), flush=True)

                continue
            except EOFError:
                if entrada is None:
                    print()

                return 0

            if not linea:
                return 0

            corte_pendiente = False  # a normal line resets the Ctrl+C streak

            if entrada is not None and not mudo:
                print(f"{indicador}{linea.rstrip()}", flush=True)

            if sesion.linea(linea) == "salir":
                return 0
    finally:
        _guardar_historial(readline)
        sesion.cerrar()


def main(argv=None) -> int:
    return run(argv)


if __name__ == "__main__":
    raise SystemExit(main())
