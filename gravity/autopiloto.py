"""What Gravity does on its own, without an explicit command.

Three things, within the session:

- **Learns from the user**: user messages are stored as material. Once there is
  enough (1.2 kB), an `aprender` pass with the usual exam tests it; if the exam
  accepts it, the new weights are saved to the checkpoint.
- **Learns from its mistakes**: if the user corrects a reply («no, es…»,
  «mal», «te equivocaste»), the question, the wrong answer and the correction are
  logged and fed into the next pass as new material.
- **Self-improves**: when a session with real conversation closes, it starts an
  `evolve` round in the background; the next session opens with the improved
  checkpoint (or the same one, if the exam rejected it).

None of this bypasses the guard: if the replay set degrades by more than
0.05 bits/byte, the weights are left untouched and this is reported.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import threading
from pathlib import Path

from .idioma import t

# UMBRAL_BYTES: the exam needs ~1.5 kB to hold out its split.
RAIZ = Path(__file__).resolve().parents[1]
UMBRAL_BYTES = 1500
PASOS_AUTO = 120

# What sounds like a correction: «no, es…», «mal», «te equivocaste», «eso no es así».
EMPIEZA_ERROR = re.compile(
    r"^\s*(no\b|nop\b|mal\b|eso no|así no|asi no|incorrecto|equivocado|"
    r"te equivocaste|te has equivocado|nada que ver|en realidad)",
    re.IGNORECASE,
)
RUTA = re.compile(r"(?:^|\s)((?:~|\.{0,2})/[^\s]+|[A-Za-z]:\\[^\s]+)")


def parece_correccion(texto: str) -> bool:
    return bool(EMPIEZA_ERROR.match(texto or ""))


def limpiar_correccion(texto: str) -> str:
    """«no, es que soy Gravity» → «soy Gravity»: only the correct part is learned."""
    # First the negation, then the «es que» lead-in.
    limpio = re.sub(
        r"^\s*(no|nop|mal|incorrecto|eso no|así no|asi no|equivocado|"
        r"te equivocaste|te has equivocado|nada que ver|en realidad)\b[ ,:;\-–—]*",
        "", texto or "", flags=re.IGNORECASE,
    )
    limpio = re.sub(r"^\s*(se dice|es que|es|sería|seria|quiero decir)\b[ ,:;\-–—]*",
                    "", limpio, flags=re.IGNORECASE)
    return limpio.strip() or (texto or "").strip()


def extraer_rutas(texto: str) -> list[Path]:
    """Paths that actually exist, so «aprende de /esto» works without a command."""
    vistas: list[Path] = []

    for bruto in RUTA.findall(texto or ""):
        candidato = Path(bruto.strip(".,;:!?\"'()[]{}")).expanduser()

        try:
            existe = candidato.exists()
        except OSError:
            existe = False

        if existe and candidato not in vistas:
            vistas.append(candidato)

    return vistas


class Autopiloto:
    """Learns between turns. Never blocks the conversation."""

    def __init__(self, sesion, umbral: int = UMBRAL_BYTES, pasos: int = PASOS_AUTO,
                 hilo: bool = True, evolve_al_salir: bool = True, avisar=None,
                 modo=None, confirmar=None):
        from .modos import AUTO

        self.sesion = sesion
        self.modo = modo or AUTO
        self.confirmar = confirmar or (lambda texto: False)

        # In bypass the mode's threshold wins: it learns from almost anything.
        if self.modo.umbral is not None:
            umbral = self.modo.umbral

        # plan_bytes: what it would learn if it were in auto mode.
        self.umbral = umbral
        self.pasos = pasos
        self.hilo = hilo
        self.evolve_al_salir = evolve_al_salir
        self.avisar = avisar or (lambda texto: None)
        self.material = bytearray()
        self.avisos: list[str] = []
        self.turnos = 0
        self.correcciones = 0
        self.pasadas = 0
        self.plan_bytes = 0
        self._plan_avisado = False
        self._hilo = None
        self._candado = threading.Lock()

    # ------------------------------------------------------------------ #
    # input
    # ------------------------------------------------------------------ #
    def apuntar(self, texto: str) -> None:
        """Store what the user typed as learning material."""
        limpio = (texto or "").strip()

        if len(limpio) < 12:  # «hola», «ok», «sí»: nothing to learn
            return

        if not self.modo.aprende:
            if self.modo.nombre == "plan":
                self.plan_bytes += len(limpio)

                if not self._plan_avisado:  # once, not on every message
                    self._plan_avisado = True
                    self.avisar(t(
                        "en plan no aprendo; lo apunto y te digo cuánto sería (/modelo)",
                        "in plan I don't learn; I keep count and tell you how much (/model)",
                    ))

            return

        with self._candado:
            self.material.extend(limpio.encode("utf-8") + b"\n\n")
            lleno = len(self.material) >= self.umbral

        if lleno:
            self.lanzar()

    def apuntar_material(self, raw: bytes) -> None:
        """Material not typed at the keyboard (a file dropped into the chat)."""
        if not raw or not self.modo.aprende:
            return

        with self._candado:
            self.material.extend(raw + b"\n\n")
            lleno = len(self.material) >= self.umbral

        if lleno:
            self.lanzar()

    def corregir(self, pregunta: str, mala: str, buena: str) -> None:
        """A mistake logged in the session: the correct answer is what gets learned."""
        if not self.modo.corrige:
            self.avisar(t("en modo lectura no apunto correcciones",
                           "in read-only mode I don't note corrections"))
            return

        if self.modo.nombre == "plan":
            self.avisar(t(f"apuntaría: «{pregunta}» → «{buena}» (en plan no se escribe)",
                           f"would note: “{pregunta}” → “{buena}” (plan writes nothing)"))
            return

        try:
            from .corregir import apuntar as apuntar_error

            apuntar_error(pregunta, mala, buena)
        except OSError as exc:  # no write permission: the session must not crash
            self.avisar(t(f"no he podido apuntar la corrección: {exc}",
                           f"couldn't note the correction: {exc}"))
            return

        self.correcciones += 1
        self.avisar(t(f"apuntado el fallo: «{pregunta}» → «{buena}»",
                       f"noted the mistake: “{pregunta}” → “{buena}”"))

    # ------------------------------------------------------------------ #
    # learning pass
    # ------------------------------------------------------------------ #
    def lanzar(self) -> bool:
        with self._candado:
            if self._hilo is not None and self._hilo.is_alive():
                return False

            material = bytes(self.material)

            if len(material) < self.umbral:
                return False

            self.material = bytearray()

        if self.hilo:
            self._hilo = threading.Thread(target=self._pasada, args=(material,), daemon=True)
            self._hilo.start()
        else:
            self._pasada(material)

        return True

    def _pasada(self, material: bytes) -> None:
        from .data import read_bytes
        from .learn import aprender
        from .cuant import aplicar
        from .io import load, save

        replay = read_bytes(RAIZ / "data/mixto") or read_bytes(RAIZ / "data/seed") or b""
        sesion = self.sesion
        self.pasadas += 1
        self.avisar(t("aprendiendo de lo que me has contado…",
                      "learning from what you told me…"))

        try:
            params, cfg, veredicto = aprender(
                # aprender runs in float: the unsaved learned weights or, if none, those on disk
                getattr(sesion, "flotantes", None) or load(sesion.weights)[0],
                sesion.cfg, material, replay,
                steps=self.pasos, lr=1e-4, ratio=0.2, tolerance=0.05,
            )
        except SystemExit:  # not enough material to examine
            self.avisar(t(
                f"aún no hay bastante: llevo {len(material)/1024:.1f} kB y el examen pide ~2",
                f"not enough yet: {len(material)/1024:.1f} kB so far, the test needs ~2",
            ))
            return
        except Exception as exc:  # noqa: BLE001 — a failed pass must not kill the session
            self.avisar(t(f"la pasada ha fallado: {exc}", f"the learning pass failed: {exc}"))
            return

        antes = veredicto["before"]["new_bpb"]
        despues = veredicto["after"]["new_bpb"]
        repaso = veredicto["after"]["replay_bpb"] - veredicto["before"]["replay_bpb"]

        if not veredicto["accepted"]:
            self.avisar(t(f"aprendido y descartado: el repaso empeoraba ({repaso:+.3f} bpb)",
                           f"learned and discarded: it was forgetting ({repaso:+.3f} bpb)"))
            return

        sesion.flotantes, sesion.cfg = params, cfg
        sesion.params = aplicar(dict(params))

        if not self.modo.guarda:
            self.avisar(t(f"aprendido en memoria ({antes:.3f} → {despues:.3f} bpb); "
                          f"en modo {self.modo.etiqueta} no se escribe el checkpoint",
                          f"learned in memory ({antes:.3f} → {despues:.3f} bpb); "
                          f"{self.modo.etiqueta} mode doesn't write the checkpoint"))
            return

        if self.modo.pregunta and not self.confirmar(
                t(f"aprendido ({antes:.3f} → {despues:.3f} bpb). ¿Lo guardo?",
                  f"learned ({antes:.3f} → {despues:.3f} bpb). Save it?")):
            self.avisar(t("no guardado: sigue solo en esta sesión",
                          "not saved: it stays in this session only"))
            return

        try:
            save(sesion.weights, params, cfg, meta=sesion.meta)
        except OSError as exc:
            self.avisar(t(f"aceptado, pero no he podido guardarlo: {exc}",
                           f"accepted, but couldn't save it: {exc}"))
            return

        self.avisar(t(f"aprendido: {antes:.3f} → {despues:.3f} bpb (repaso {repaso:+.3f})",
                       f"learned: {antes:.3f} → {despues:.3f} bpb (review {repaso:+.3f})"))

    # ------------------------------------------------------------------ #
    # shutdown
    # ------------------------------------------------------------------ #
    def cerrar(self) -> None:
        if self._hilo is not None:
            self._hilo.join(timeout=120)

        if not (self.evolve_al_salir and self.hilo and self.modo.evoluciona):
            return

        if self.turnos < max(1, self.modo.turnos_evolve):
            return

        if self.modo.pregunta and not self.confirmar(t(
            f"¿Dejo una ronda de automejora lanzada en segundo plano? ({self.turnos} turnos)",
            f"Start a self-improvement round in the background? ({self.turnos} turns)",
        )):
            return

        if os.environ.get("GRAVITY_AUTO_EVOLVE", "1") == "0":
            return

        aviso = self._lanzar_evolve()

        if aviso:
            self.avisar(aviso)

    def _lanzar_evolve(self) -> str:
        """One self-improvement round after closing, without making the user wait."""
        log = RAIZ / "weights" / "evolve-log.jsonl"

        try:
            log.parent.mkdir(parents=True, exist_ok=True)

            with log.open("ab") as salida:
                subprocess.Popen(
                    [sys.executable, "-m", "gravity", "evolve",
                     "--weights", str(self.sesion.weights), "--replace",
                     "--rounds", "1", "--steps", "40", "--lr", "1e-4"],
                    cwd=str(RAIZ), stdout=salida, stderr=salida,
                    start_new_session=True,
                )
        except OSError as exc:
            return t(f"no he podido lanzar la automejora: {exc}",
                     f"couldn't start self-improvement: {exc}")

        return t(
            "automejora lanzada en segundo plano; la próxima sesión abre con lo que se acepte",
            "self-improvement started in the background; next session opens with what passes",
        )
