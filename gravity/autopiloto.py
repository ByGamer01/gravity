"""Lo que Gravity hace solo, sin que se lo pidas con un comando.

Tres cosas, dentro de la sesión:

- **Aprende de ti**: lo que escribes se guarda como material. Cuando hay
  suficiente (1,2 kB), una pasada de `aprender` con el examen de siempre lo
  prueba; si el examen lo acepta, los pesos nuevos se guardan en el checkpoint.
- **Aprende de sus errores**: si al responderle le corriges («no, es…»,
  «mal», «te equivocaste»), se apunta la pregunta, la respuesta mala y la tuya,
  y entra en la siguiente pasada como material nuevo.
- **Se mejora solo**: al cerrar una sesión con conversación de verdad, deja
  lanzada una ronda de `evolve` en segundo plano; la siguiente sesión abre ya
  con el checkpoint mejorado (o igual, si el examen la rechazó).

Nada de esto pisa el freno: si el repaso empeora más de 0,05 bits/byte, los
pesos no se tocan y se dice.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import threading
from pathlib import Path

from .idioma import t

RAIZ = Path(__file__).resolve().parents[1]
UMBRAL_BYTES = 1500  # el examen necesita ~1,5 kB para poder reservar su trozo
PASOS_AUTO = 120

# Lo que suena a corrección: «no, es…», «mal», «te equivocaste», «eso no es así».
EMPIEZA_ERROR = re.compile(
    r"^\s*(no\b|nop\b|mal\b|eso no|así no|asi no|incorrecto|equivocado|"
    r"te equivocaste|te has equivocado|nada que ver|en realidad)",
    re.IGNORECASE,
)
RUTA = re.compile(r"(?:^|\s)((?:~|\.{0,2})/[^\s]+|[A-Za-z]:\\[^\s]+)")


def parece_correccion(texto: str) -> bool:
    return bool(EMPIEZA_ERROR.match(texto or ""))


def limpiar_correccion(texto: str) -> str:
    """«no, es que soy Gravity» → «soy Gravity»: lo que se aprende es lo correcto."""
    limpio = re.sub(
        r"^\s*(no|nop|mal|incorrecto|eso no|así no|asi no|equivocado|"
        r"te equivocaste|te has equivocado|nada que ver|en realidad)\b[ ,:;\-–—]*",
        "", texto or "", flags=re.IGNORECASE,
    )
    # «no, es que soy Gravity» → «soy Gravity»: también se cae el «es que».
    limpio = re.sub(r"^\s*(se dice|es que|es|sería|seria|quiero decir)\b[ ,:;\-–—]*",
                    "", limpio, flags=re.IGNORECASE)
    return limpio.strip() or (texto or "").strip()


def extraer_rutas(texto: str) -> list[Path]:
    """Rutas que existen de verdad, para poder decir «aprende de /esto» sin comando."""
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
    """El que aprende entre turno y turno. Nunca bloquea la conversación."""

    def __init__(self, sesion, umbral: int = UMBRAL_BYTES, pasos: int = PASOS_AUTO,
                 hilo: bool = True, evolve_al_salir: bool = True, avisar=None,
                 modo=None, confirmar=None):
        from .modos import AUTO

        self.sesion = sesion
        self.modo = modo or AUTO
        self.confirmar = confirmar or (lambda texto: False)
        # En bypass el modo manda: aprende con casi cualquier cosa.
        if self.modo.umbral is not None:
            umbral = self.modo.umbral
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
        self.plan_bytes = 0        # lo que aprendería si estuviera en auto
        self._plan_avisado = False
        self._hilo = None
        self._candado = threading.Lock()

    # ------------------------------------------------------------------ #
    # lo que entra
    # ------------------------------------------------------------------ #
    def apuntar(self, texto: str) -> None:
        """Guarda lo que ha escrito el usuario como material de aprendizaje."""
        limpio = (texto or "").strip()
        if len(limpio) < 12:  # «hola», «ok», «sí»: no hay nada que aprender
            return
        if not self.modo.aprende:
            if self.modo.nombre == "plan":
                self.plan_bytes += len(limpio)
                if not self._plan_avisado:  # una vez, no en cada mensaje
                    self._plan_avisado = True
                    self.avisar(t("en plan no aprendo; lo apunto y te digo cuánto sería (/modelo)",
                                  "in plan I don't learn; I keep count and tell you how much (/model)"))
            return
        with self._candado:
            self.material.extend(limpio.encode("utf-8") + b"\n\n")
            lleno = len(self.material) >= self.umbral
        if lleno:
            self.lanzar()

    def apuntar_material(self, raw: bytes) -> None:
        """Material que no viene del teclado (un fichero que has soltado en el chat)."""
        if not raw or not self.modo.aprende:
            return
        with self._candado:
            self.material.extend(raw + b"\n\n")
            lleno = len(self.material) >= self.umbral
        if lleno:
            self.lanzar()

    def corregir(self, pregunta: str, mala: str, buena: str) -> None:
        """Un fallo apuntado en la sesión: la respuesta buena es lo que se aprende."""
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
        except OSError as exc:  # sin permisos de escritura: no se cae la sesión
            self.avisar(t(f"no he podido apuntar la corrección: {exc}",
                           f"couldn't note the correction: {exc}"))
            return
        self.correcciones += 1
        self.avisar(t(f"apuntado el fallo: «{pregunta}» → «{buena}»",
                       f"noted the mistake: “{pregunta}” → “{buena}”"))

    # ------------------------------------------------------------------ #
    # la pasada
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
        self.avisar(t("aprendiendo de lo que me has contado…", "learning from what you told me…"))
        try:
            params, cfg, veredicto = aprender(
                # aprender va en float: lo aprendido sin guardar o, si no hay, lo del disco
                getattr(sesion, "flotantes", None) or load(sesion.weights)[0], sesion.cfg, material, replay,
                steps=self.pasos, lr=1e-4, ratio=0.2, tolerance=0.05,
            )
        except SystemExit:  # material insuficiente para examinarlo
            self.avisar(t(f"aún no hay bastante: llevo {len(material)/1024:.1f} kB y el examen pide ~2",
                           f"not enough yet: {len(material)/1024:.1f} kB so far, the test needs ~2"))
            return
        except Exception as exc:  # noqa: BLE001 — una pasada fallida no mata la sesión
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
            self.avisar(t("no guardado: sigue solo en esta sesión", "not saved: it stays in this session only"))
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
    # cerrar
    # ------------------------------------------------------------------ #
    def cerrar(self) -> None:
        if self._hilo is not None:
            self._hilo.join(timeout=120)
        if not (self.evolve_al_salir and self.hilo and self.modo.evoluciona):
            return
        if self.turnos < max(1, self.modo.turnos_evolve):
            return
        if self.modo.pregunta and not self.confirmar(
                t(f"¿Dejo una ronda de automejora lanzada en segundo plano? ({self.turnos} turnos)",
                  f"Start a self-improvement round in the background? ({self.turnos} turns)")):
            return
        if os.environ.get("GRAVITY_AUTO_EVOLVE", "1") == "0":
            return
        aviso = self._lanzar_evolve()
        if aviso:
            self.avisar(aviso)

    def _lanzar_evolve(self) -> str:
        """Una ronda de automejora después de cerrar, sin dejarte esperando."""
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
        return t("automejora lanzada en segundo plano; la próxima sesión abre con lo que se acepte",
                 "self-improvement started in the background; next session opens with what passes")
