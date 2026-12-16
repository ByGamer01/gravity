"""The TUI: bare `gravity` takes over the whole terminal.

    gravity                 # the TUI
    gravity --tema azul     # another theme (oscuro, claro, azul, terminal)
    gravity -t              # the plain line-based CLI
    gravity -p              # plain mode, no screen (Raspberry Pi, SSH)

On first run it asks for theme and language (English by default), warns that
it can be wrong and asks to trust the folder; everything is stored in
~/.gravity/ajustes.json. /tema and /idioma reopen the selectors.
Layout: welcome header with the moon at the top, the conversation in the middle
(PgUp/PgDn), the input box and a mode line at the bottom. Built on `curses`
from the standard library. The session is the same `repl.Sesion` as the CLI,
with its commands and forgetting guard: only the rendering differs.
"""

from __future__ import annotations

import argparse
import queue
import sys
import textwrap
import threading
from collections import defaultdict

from . import __version__
from .idioma import IDIOMAS, t
from .logo import BLOQUE, PALETA, SPRITE

SALIR_CTRL_D = "\x04"

# 256-color codes: background, text, dim, accent, user input and borders.
# `luna` overrides PALETA when the cream color would not show on that background.
TEMAS = {
    "oscuro": {"titulo": "Oscuro", "nota": "gris casi negro", "title": "Dark",
               "note": "almost-black grey", "fondo": 234, "texto": 252,
               "tenue": 245, "acento": 111, "usuario": 117, "borde": 239, "luna": {}},
    "claro": {"titulo": "Claro", "nota": "fondo blanco, letra oscura", "title": "Light",
              "note": "white background, dark text", "fondo": 255, "texto": 236,
              "tenue": 244, "acento": 25, "usuario": 31, "borde": 250,
              "luna": {"#": "179", "%": "137", ".": "136", "+": "250"}},
    "azul": {"titulo": "Azul", "nota": "azul noche", "title": "Blue", "note": "midnight blue",
             "fondo": 17, "texto": 189,
             "tenue": 104, "acento": 117, "usuario": 159, "borde": 61, "luna": {"+": "60"}},
    "terminal": {"titulo": "Terminal", "nota": "los colores de tu terminal", "title": "Terminal",
                 "note": "your terminal's own colours", "fondo": -1,
                 "texto": -1, "tenue": 244, "acento": 111, "usuario": 117, "borde": 240,
                 "luna": {}},
}
ROLES = ("texto", "tenue", "acento", "usuario", "borde")

# Header mascot: the logo moon, scaled down (same colors).
LUNITA = [
    " .  ##%   ",
    "   ####% +",
    "   ####%  ",
    " +  ##%  .",
]

# Shown when typing «/»: Sesion commands plus TUI-specific ones, in both
# languages (Sesion accepts both names for each).
COMANDOS = [
    ("/ayuda", "todos los comandos, con su uso", "/help", "every command, with its usage"),
    ("/modelo", "qué hay cargado", "/model", "what's loaded"),
    ("/modo", "cambiar de modo (o shift+tab)", "/mode", "change mode (or shift+tab)"),
    ("/esfuerzo", "cuánto habla: bajo, medio o alto", "/effort",
     "how much it says: low, medium or high"),
    ("/tema", "cambiar el aspecto", "/theme", "change the look"),
    ("/idioma", "español o inglés", "/language", "English or Spanish"),
    ("/aprender", "aprender un fichero o carpeta, con su examen", "/learn",
     "learn a file or folder, with its test"),
    ("/guardar", "escribir en disco lo aprendido", "/save", "write what it learned to disk"),
    ("/corregir", "apuntar un fallo y la respuesta buena", "/fix",
     "note a mistake and the right answer"),
    ("/mejorar", "una ronda de automejora", "/evolve", "one self-improvement round"),
    ("/parametros", "ver o cambiar temperatura, top_k…", "/params",
     "see or change temperature, top_k…"),
    ("/stats", "enseñar u ocultar la velocidad", "/stats", "show or hide the speed"),
    ("/limpiar", "borrar la charla", "/clear", "clear the conversation"),
    ("/salir", "terminar", "/exit", "quit"),
]
MENU_MAX = 8


def sugerencias(texto: str) -> list[tuple[str, str]]:
    """Commands matching the typed prefix, as long as it is «/something» with no spaces."""
    if not texto.startswith("/") or " " in texto:
        return []

    lista = [(t(es, en), t(que_es, que_en)) for es, que_es, en, que_en in COMANDOS]
    return [c for c in lista if c[0].startswith(texto.lower())]


# For a model this small, effort means how long it may talk: bytes per reply.
ESFUERZOS = {"bajo": 80, "medio": 200, "alto": 400}
NIVELES_EN = {"bajo": "low", "medio": "medium", "alto": "high"}


def nivel(clave: str) -> str:
    return t(clave, NIVELES_EN[clave])


def aplicar_tema(pantalla, nombre: str) -> dict:
    """Set up the theme color pairs and paint the background. Returns one attribute per role."""
    import curses

    if not curses.has_colors():
        return defaultdict(int)

    tema = TEMAS.get(nombre, TEMAS["oscuro"])

    def c(n: int) -> int:  # on 8-color terminals, out-of-range colors fall back to the default
        return n if n < curses.COLORS else -1

    fondo = c(tema["fondo"])
    estilos: dict = defaultdict(int)

    for i, rol in enumerate(ROLES, start=1):
        curses.init_pair(i, c(tema[rol]), fondo)
        estilos[rol] = curses.color_pair(i)

    for i, (ch, codigo) in enumerate({**PALETA, **tema["luna"]}.items(), start=10):
        curses.init_pair(i, c(int(codigo)), fondo)
        estilos[ch] = curses.color_pair(i)

    pantalla.bkgd(" ", estilos["texto"])
    return estilos


def fila_luna(fila: str, estilos: dict) -> list:
    return [("  " if ch == " " else BLOQUE, estilos[ch]) for ch in fila]


def estilo(linea: str) -> str:
    """Role of a conversation line: user input, notices or other."""
    if linea.startswith("❯ "):
        return "usuario"

    if linea.startswith(("· ", "  [")):
        return "tenue"

    return "texto"


class Charla:
    """Acts as the Sesion `out`: stores what it writes and signals a repaint."""

    def __init__(self):
        self.lineas = [""]
        self.pintar = lambda: None

    def write(self, texto: str) -> int:
        partes = texto.split("\n")
        self.lineas[-1] += partes[0]
        self.lineas.extend(partes[1:])
        self.pintar()
        return len(texto)

    def flush(self) -> None:
        pass

    def limpiar(self) -> None:
        self.lineas = [""]


def envolver(lineas: list[str], ancho: int) -> list[tuple[str, str]]:
    """Wrap each line to the terminal width; each piece keeps its line's role."""
    ancho = max(1, ancho)
    filas = []

    for linea in lineas:
        rol = estilo(linea)
        sangria = "  " if linea.startswith(("❯ ", "⏺ ")) else ""

        for trozo in textwrap.wrap(linea, ancho, drop_whitespace=False, replace_whitespace=False,
                                   subsequent_indent=sangria) or [""]:
            filas.append((trozo, rol))

    return filas


class Editor:
    """The input line: cursor, deletion and history with ↑/↓."""

    def __init__(self):
        self.texto = ""
        self.cursor = 0
        self.historial: list[str] = []
        self._i = 0

    def tecla(self, k) -> str | None:
        """Return the line when Enter is pressed; None while typing."""
        import curses

        if k in ("\n", "\r", curses.KEY_ENTER):
            linea, self.texto, self.cursor = self.texto, "", 0

            if linea.strip():
                self.historial.append(linea)

            self._i = len(self.historial)
            return linea

        if k in ("\x7f", "\b", curses.KEY_BACKSPACE):
            if self.cursor:
                self.texto = self.texto[: self.cursor - 1] + self.texto[self.cursor:]
                self.cursor -= 1
        elif k == curses.KEY_DC:
            self.texto = self.texto[: self.cursor] + self.texto[self.cursor + 1:]
        elif k == curses.KEY_LEFT:
            self.cursor = max(0, self.cursor - 1)
        elif k == curses.KEY_RIGHT:
            self.cursor = min(len(self.texto), self.cursor + 1)
        elif k in (curses.KEY_HOME, "\x01"):
            self.cursor = 0
        elif k in (curses.KEY_END, "\x05"):
            self.cursor = len(self.texto)
        elif k == "\x15":  # Ctrl+U
            self.texto, self.cursor = "", 0
        elif k in (curses.KEY_UP, curses.KEY_DOWN) and self.historial:
            paso = -1 if k == curses.KEY_UP else 1
            self._i = max(0, min(len(self.historial), self._i + paso))
            self.texto = self.historial[self._i] if self._i < len(self.historial) else ""
            self.cursor = len(self.texto)
        elif isinstance(k, str) and k.isprintable():
            self.texto = self.texto[: self.cursor] + k + self.texto[self.cursor:]
            self.cursor += len(k)

        return None


def _segmentos(pantalla, y: int, x: int, segmentos, ancho: int) -> None:
    import curses

    for texto, atributo in segmentos:
        if x >= ancho:
            return

        try:
            pantalla.addnstr(y, x, texto, ancho - x, atributo)
        except curses.error:  # the last screen cell always raises
            pass

        x += len(texto)


class Tui:
    def __init__(self, pantalla, sesion, charla: Charla, tema: str):
        # subido: rows scrolled up from the bottom; elegido: highlighted command in the «/»
        # menu; preguntas: confirmations from the autopilot thread.
        self.p = pantalla
        self.sesion = sesion
        self.charla = charla
        self.tema = tema
        self.e = aplicar_tema(pantalla, tema)
        self.editor = Editor()
        self.subido = 0
        self.estado = ""
        self.esfuerzo = "medio"
        self.elegido = 0
        self.preguntas: queue.Queue = queue.Queue()
        charla.pintar = self.pintar

    # ------------------------------------------------------------------ #
    # first-run screens
    # ------------------------------------------------------------------ #
    def _fija(self, filas) -> None:
        self.p.erase()
        ancho = self.p.getmaxyx()[1] - 1

        for y, fila in enumerate(filas[: self.p.getmaxyx()[0] - 1], start=1):
            _segmentos(self.p, y, 2, fila, ancho)

        self.p.refresh()

    def _cursor(self, visible: bool) -> None:
        import curses

        try:
            curses.curs_set(1 if visible else 0)
        except curses.error:
            pass

    def _titulo(self) -> list:
        import curses

        return [(t("Bienvenido a Gravity", "Welcome to Gravity"), self.e["acento"] | curses.A_BOLD),
                (f" v{__version__}", self.e["tenue"])]

    def elegir_tema(self) -> str:
        """Theme selector: the theme is applied to the whole screen as the cursor moves."""
        import curses

        nombres = list(TEMAS)
        i = nombres.index(self.tema) if self.tema in TEMAS else 0
        self.p.timeout(-1)
        self._cursor(False)

        try:
            while True:
                self.e = e = aplicar_tema(self.p, nombres[i])
                negrita = curses.A_BOLD
                filas = [self._titulo(), [],
                         [(t("Elige cómo se ve en la terminal",
                             "Choose how it looks in your terminal"), e["texto"] | negrita)],
                         [(t("Lo cambias cuando quieras con /tema",
                             "Change it any time with /theme"), e["tenue"])], []]

                for j, nombre in enumerate(nombres):
                    elegido = j == i
                    filas.append([
                        ("❯ " if elegido else "  ", e["acento"]),
                        (f"{j + 1}. {t(TEMAS[nombre]['titulo'], TEMAS[nombre]['title']):<10}",
                         e["acento"] | negrita if elegido else e["texto"]),
                        (t(TEMAS[nombre]["nota"], TEMAS[nombre]["note"]), e["tenue"]),
                    ])

                filas.append([])
                muestra = [[(t("❯ ¿quién eres?", "❯ who are you?"), e["usuario"] | negrita)],
                           [(t("Soy Gravity, una IA muy pequeña.",
                               "I'm Gravity, a very small AI."), e["texto"])]]

                for k, fila in enumerate(SPRITE):
                    filas.append([("  ", 0), *fila_luna(fila, e), ("    ", 0),
                                  *(muestra[k - 3] if 3 <= k < 5 else [])])

                filas += [[], [(t("Enter para elegir · ↑↓ para moverte",
                                  "Enter to choose · ↑↓ to move"), e["tenue"])]]
                self._fija(filas)
                k = self.p.get_wch()

                if k in ("\n", "\r", curses.KEY_ENTER):
                    self.tema = nombres[i]
                    return self.tema

                if k in (curses.KEY_UP, "k"):
                    i = (i - 1) % len(nombres)
                elif k in (curses.KEY_DOWN, "j", "\t"):
                    i = (i + 1) % len(nombres)
                elif isinstance(k, str) and k.isdigit() and 1 <= int(k) <= len(nombres):
                    i = int(k) - 1
        finally:
            self.p.timeout(250)
            self._cursor(True)

    def elegir_idioma(self) -> str:
        """English or Spanish for the interface. Applied as soon as the cursor moves."""
        import curses

        from . import idioma

        codigos = list(IDIOMAS)
        i = codigos.index(idioma.ACTUAL) if idioma.ACTUAL in codigos else 0
        self.p.timeout(-1)
        self._cursor(False)

        try:
            while True:
                idioma.poner(codigos[i])
                e, negrita = self.e, curses.A_BOLD
                filas = [self._titulo(), [],
                         [(t("Elige el idioma", "Choose your language"), e["texto"] | negrita)],
                         [(t("Lo cambias cuando quieras con /idioma",
                             "Change it any time with /language"), e["tenue"])], []]

                for j, codigo in enumerate(codigos):
                    elegido = j == i
                    filas.append([("❯ " if elegido else "  ", e["acento"]),
                                  (f"{j + 1}. {IDIOMAS[codigo]}",
                                   e["acento"] | negrita if elegido else e["texto"])])

                filas += [[], [(t("Enter para elegir · ↑↓ para moverte",
                                  "Enter to choose · ↑↓ to move"), e["tenue"])]]
                self._fija(filas)
                k = self.p.get_wch()

                if k in ("\n", "\r", curses.KEY_ENTER):
                    return codigos[i]

                if k in (curses.KEY_UP, curses.KEY_DOWN, "k", "j", "\t"):
                    i = (i + (1 if k in (curses.KEY_DOWN, "j", "\t") else -1)) % len(codigos)
                elif isinstance(k, str) and k.isdigit() and 1 <= int(k) <= len(codigos):
                    i = int(k) - 1
        finally:
            self.p.timeout(250)
            self._cursor(True)

    def avisos(self) -> None:
        """What to know before starting; shown only once."""
        import curses

        e, negrita = self.e, curses.A_BOLD
        puntos = [
            (t("Gravity puede equivocarse.", "Gravity can make mistakes."),
             t("Es un modelo muy pequeño: revisa lo que responde, sobre todo\n"
               "antes de dejarle ejecutar comandos con !.",
               "It's a very small model: check what it says, especially\n"
               "before letting it run commands with !.").split("\n")),
            (t("Aprende de lo que le escribes.", "It learns from what you write."),
             t("En modo auto guarda lo que pasa el examen de olvido;\n"
               "con /modo plan no toca nada y solo te dice lo que haría.",
               "In auto mode it keeps what passes the forgetting test;\n"
               "in /mode plan it touches nothing and just tells you "
               "what it would do.").split("\n")),
            (t("Todo se queda en tu ordenador.", "Everything stays on your computer."),
             [t("Los pesos, lo que aprende y tus correcciones no salen de aquí.",
                "The weights, what it learns and your corrections never leave it.")]),
        ]
        filas = [self._titulo(), [], [(t("Antes de empezar:", "Before you start:"),
                                       e["texto"] | negrita)], []]

        for n, (titulo, detalle) in enumerate(puntos, start=1):
            filas.append([(f"{n}. ", e["tenue"]), (titulo, e["texto"] | negrita)])
            filas += [[("   " + linea, e["tenue"])] for linea in detalle]
            filas.append([])

        filas.append([(t("Pulsa Enter para continuar", "Press Enter to continue"),
                       e["acento"] | negrita)])
        self.p.timeout(-1)
        self._cursor(False)

        try:
            while True:
                self._fija(filas)

                if self.p.get_wch() in ("\n", "\r", curses.KEY_ENTER):
                    return
        finally:
            self.p.timeout(250)
            self._cursor(True)


    def confiar(self, carpeta: str, es_casa: bool) -> bool:
        """Trust this folder? Gravity reads the paths the user names and runs `!` commands."""
        import curses

        e, negrita = self.e, curses.A_BOLD
        ancho = max(20, self.p.getmaxyx()[1] - 6)
        parrafos = [
            t("Comprobación rápida: ¿es un proyecto tuyo o uno de confianza? (Tu propio "
              "código, un proyecto libre conocido o trabajo de tu equipo.) Si no, échale "
              "un vistazo a lo que hay en la carpeta antes de seguir.",
              "Quick safety check: is this a project you created or one you trust? (Your "
              "own code, a well-known open source project, or work from your team.) If "
              "not, take a moment to review what's in this folder first."),
            t("Gravity podrá leer los ficheros que nombres, aprender de ellos y ejecutar "
              "los comandos que le pidas con !. ",
              "Gravity will be able to read the files you name, learn from them and run "
              "the commands you give it with !. ")
            + (t("Es tu carpeta personal, así que el «sí» dura solo esta sesión.",
                 "This is your home folder, so Yes lasts for this session only.")
               if es_casa else t("El «sí» se recuerda para esta carpeta.",
                                 "Yes is remembered for this folder.")),
        ]
        opciones = [t("No, salir", "No, exit"),
                    t("Sí, confío en esta carpeta", "Yes, I trust this folder")]
        i = 0
        self.p.timeout(-1)
        self._cursor(False)

        try:
            while True:
                filas = [[("─" * ancho, e["acento"])],
                         [(t("Accediendo a la carpeta:", "Accessing folder:"),
                           e["acento"] | negrita)], [],
                         [(carpeta, e["texto"] | negrita)], []]

                for parrafo in parrafos:
                    filas += [[(l, e["texto"])] for l in textwrap.wrap(parrafo, ancho)]
                    filas.append([])

                for j, texto in enumerate(opciones):
                    elegido = j == i
                    filas.append([("❯ " if elegido else "  ", e["acento"]),
                                  (texto, e["acento"] | negrita if elegido else e["texto"])])

                filas += [[], [(t("Enter para confirmar · Esc para cancelar",
                                  "Enter to confirm · Esc to cancel"), e["tenue"])]]
                self._fija(filas)
                k = self.p.get_wch()

                if k in ("\n", "\r", curses.KEY_ENTER):
                    return i == 1

                if k == "\x1b":
                    return False

                if k in (curses.KEY_UP, curses.KEY_DOWN, "k", "j", "\t"):
                    i = 1 - i
                elif k in ("1", "2"):
                    i = int(k) - 1
        finally:
            self.p.timeout(250)
            self._cursor(True)

    # ------------------------------------------------------------------ #
    # the session
    # ------------------------------------------------------------------ #
    def bienvenida(self, ancho: int) -> list:
        """Header: the small moon, identity, effort and location; plus the mode notice."""
        import curses
        import os

        s, e, negrita = self.sesion, self.e, curses.A_BOLD
        casa = os.path.expanduser("~")
        carpeta = os.getcwd()

        if carpeta.startswith(casa):
            carpeta = "~" + carpeta[len(casa):]

        derecha = [[],
                   [("Gravity", e["texto"] | negrita), (f" v{__version__}", e["tenue"])],
                   [(t(f"Modelo local con esfuerzo {nivel(self.esfuerzo)}",
                       f"Local model with {nivel(self.esfuerzo)} effort"), e["tenue"])],
                   [(carpeta, e["tenue"])]]
        filas = [[("  ", 0), *fila_luna(fila, e), ("  ", 0), *texto]
                 for fila, texto in zip(LUNITA, derecha)]
        filas += [
            [],
            [("  │ ", e["acento"]),
             (t(f"Modo {s.modo.etiqueta}: {s.modo.descripcion}.",
                f"{s.modo.etiqueta.capitalize()} mode: {s.modo.descripcion}."),
              e["texto"] | negrita)],
            [("  │ ", e["acento"]),
             (t("Cambia con shift+tab o /modo · /esfuerzo dice cuánto habla · /tema el aspecto",
                "Change it with shift+tab or /mode · /effort sets how much it says · "
                "/theme the look"), e["tenue"])],
            [("  │ ", e["acento"]),
             (t("Gravity puede equivocarse: revisa lo que responde.",
                "Gravity can make mistakes: check what it says."), e["tenue"])],
            [],
        ]
        return filas

    def pintar(self) -> None:
        import curses

        alto, ancho = self.p.getmaxyx()
        self.p.erase()

        if alto < 8 or ancho < 24:
            _segmentos(self.p, 0, 0,
                       [(t("agranda la terminal", "make the terminal bigger"), self.e["tenue"])],
                       ancho - 1)
            self.p.refresh()
            return

        # y0 is the effort row; the conversation sits above it.
        e, s, w = self.e, self.sesion, ancho - 1
        negrita = curses.A_BOLD
        menu = sugerencias(self.editor.texto)[:MENU_MAX]
        y0 = alto - 4 - (len(menu) or 1)
        hueco = y0
        filas = self.bienvenida(w) + [
            [("  " + trozo, e[rol] | (negrita if rol == "usuario" else 0))]
            for trozo, rol in envolver(self.charla.lineas, w - 2)]
        self.subido = min(self.subido, max(0, len(filas) - hueco))
        fin = len(filas) - self.subido

        for y, fila in enumerate(filas[max(0, fin - hueco):fin]):
            _segmentos(self.p, y, 0, fila, w)

        # above the box: current activity on the left, effort on the right
        if self.estado:
            _segmentos(self.p, y0, 2, [("✻ ", e["acento"]), (self.estado, e["acento"])], w)
        elif self.subido:
            _segmentos(self.p, y0, 2,
                       [(t(f"↑ {self.subido} filas · AvPág baja",
                           f"↑ {self.subido} rows · PgDn goes down"), e["tenue"])],
                       w)

        esfuerzo = f" {nivel(self.esfuerzo)} · {t('/esfuerzo', '/effort')}  "
        _segmentos(self.p, y0, w - len(esfuerzo) - 1,
                   [("●", e["acento"]), (esfuerzo, e["tenue"])], w)

        # input area, between two rules
        visible = w - 4
        desde = max(0, self.editor.cursor - visible)
        texto = self.editor.texto[desde:desde + visible]
        _segmentos(self.p, y0 + 1, 0, [("─" * w, e["borde"])], w)

        if texto:
            _segmentos(self.p, y0 + 2, 0, [("❯ ", e["texto"]), (texto, e["texto"])], w)
        else:
            _segmentos(self.p, y0 + 2, 0, [("❯ ", e["texto"]),
                                           (t('Prueba "¿quién eres?" o escribe / para los '
                                              'comandos',
                                              'Try "who are you?" or type / for commands'),
                                            e["tenue"])], w)

        _segmentos(self.p, y0 + 3, 0, [("─" * w, e["borde"])], w)

        # below: the «/» menu while typing a command; otherwise the mode
        if menu:
            self.elegido = min(self.elegido, len(menu) - 1)

            for i, (orden, que) in enumerate(menu):
                marcado = i == self.elegido
                _segmentos(self.p, y0 + 4 + i, 0, [
                    (f"  {orden:<14}", e["acento"] | negrita if marcado else e["texto"]),
                    (que, e["acento"] if marcado else e["tenue"])], w)

            self.p.move(y0 + 2, 2 + self.editor.cursor - desde)
            self.p.refresh()
            return

        pie = [("  ▸▸ ", e["acento"]),
               (t(f"modo {s.modo.etiqueta}", f"{s.modo.etiqueta} mode"), e["acento"] | negrita),
               (t(" (shift+tab para cambiar)", " (shift+tab to cycle)"), e["tenue"])]

        if s.pendiente:
            pie.append((t(" · sin guardar: /guardar", " · unsaved: /save"), e["acento"]))

        pie.append((t(" · Ctrl+C dos veces sale", " · Ctrl+C twice exits"), e["tenue"]))
        _segmentos(self.p, alto - 1, 0, pie, w)

        self.p.move(y0 + 2, 2 + self.editor.cursor - desde)
        self.p.refresh()

    def confirmar(self, texto: str) -> bool:
        """`[s/N]` prompt above the box.

        Asked from the autopilot thread, answered by the main loop.
        """
        if threading.current_thread() is not threading.main_thread():
            hueco: list[bool] = []
            listo = threading.Event()
            self.preguntas.put((texto, hueco, listo))
            listo.wait()
            return bool(hueco and hueco[0])

        anterior, self.estado = self.estado, f"{texto} {t('[s/N]', '[y/N]')}"
        self.pintar()
        self.p.timeout(-1)

        try:
            k = self.p.get_wch()
        except KeyboardInterrupt:
            k = "n"
        finally:
            self.p.timeout(250)
            self.estado = anterior

        si = isinstance(k, str) and k.lower() in ("s", "y")
        self.charla.write(f"· {texto} {t('sí', 'yes') if si else 'no'}\n")
        return si

    def _atender_preguntas(self) -> None:
        while not self.preguntas.empty():
            texto, hueco, listo = self.preguntas.get()
            hueco.append(self.confirmar(texto))
            listo.set()

    def cambiar_esfuerzo(self, elegido: str = "") -> None:
        """With no level, cycle to the next; with a level, set it. Persisted."""
        niveles = list(ESFUERZOS)
        elegido = {v: k for k, v in NIVELES_EN.items()}.get(elegido, elegido)

        if not elegido:
            elegido = niveles[(niveles.index(self.esfuerzo) + 1) % len(niveles)]

        if elegido not in ESFUERZOS:
            self.charla.write(f"· {t('esfuerzo', 'effort')} "
                              f"{', '.join(nivel(n) for n in niveles)}\n")
            return

        self.esfuerzo = elegido
        self.sesion.max_tokens = ESFUERZOS[elegido]
        _guardar("esfuerzo", elegido)

    def siguiente_modo(self) -> None:
        """Shift+Tab: switch to the next mode without cluttering the conversation."""
        import io

        from .modos import MODOS

        nombres = list(MODOS)
        nuevo = nombres[(nombres.index(self.sesion.modo.nombre) + 1) % len(nombres)]
        out, self.sesion.out = self.sesion.out, io.StringIO()

        try:
            self.sesion.cambiar_modo(nuevo)
        finally:
            self.sesion.out = out

    def bucle(self) -> int:
        import curses

        from .modos import MODOS

        self.p.timeout(250)
        self.p.keypad(True)
        corte = False

        while True:
            self.pintar()

            try:
                k = self.p.get_wch()
            except curses.error:          # timeout elapsed: handle whatever the autopilot sent
                self.sesion._volcar_avisos()
                self._atender_preguntas()
                continue
            except KeyboardInterrupt:
                # Two Ctrl+C in a row exit; the first only clears the line.
                if corte:
                    return 0

                corte = True
                self.editor.tecla("\x15")
                self.estado = t("Ctrl+C otra vez para salir", "Ctrl+C again to exit")
                continue

            if k == SALIR_CTRL_D and not self.editor.texto:
                return 0

            mitad = max(1, self.p.getmaxyx()[0] // 2)

            if k == curses.KEY_PPAGE:
                self.subido += mitad
                continue

            if k == curses.KEY_NPAGE:
                self.subido = max(0, self.subido - mitad)
                continue

            if k == curses.KEY_BTAB:
                self.siguiente_modo()
                continue

            if k == curses.KEY_RESIZE:
                continue

            menu = sugerencias(self.editor.texto)[:MENU_MAX]

            if menu:
                if k in (curses.KEY_UP, curses.KEY_DOWN):
                    paso = -1 if k == curses.KEY_UP else 1
                    self.elegido = (min(self.elegido, len(menu) - 1) + paso) % len(menu)
                    continue

                orden = menu[min(self.elegido, len(menu) - 1)][0]

                if k == "\t":                       # Tab completes and lets the user keep typing
                    self.editor.texto = orden + " "
                    self.editor.cursor = len(self.editor.texto)
                    continue

                if k in ("\n", "\r", curses.KEY_ENTER):  # Enter runs the highlighted one
                    self.editor.texto = orden

            antes = self.editor.texto
            linea = self.editor.tecla(k)

            if self.editor.texto != antes:
                self.elegido = 0

            corte = False
            self.estado = ""

            if linea is None or not linea.strip():
                continue

            self.subido = 0
            orden, _, resto = linea.strip().lower().partition(" ")

            if orden in ("/limpiar", "/clear"):
                self.charla.limpiar()
                self.sesion.memoria = []
                continue

            if orden in ("/tema", "/theme"):
                _guardar("tema", self.elegir_tema())
                self.e = aplicar_tema(self.p, self.tema)
                continue

            if orden in ("/esfuerzo", "/effort"):
                self.cambiar_esfuerzo(resto.strip())
                continue

            if orden in ("/idioma", "/language"):
                _guardar("idioma", self.elegir_idioma())
                continue

            self.charla.write(f"❯ {linea}\n")

            if not orden.startswith(("/", "!")) and linea.strip().lower() not in MODOS:
                self.charla.write("⏺ ")

            self.estado = t("pensando…", "thinking…")

            try:
                seguir = self.sesion.linea(linea)
            except KeyboardInterrupt:
                self.charla.write(t("\n(cortado)\n", "\n(interrupted)\n"))
                seguir = "seguir"

            self.estado = ""
            self.charla.write("\n")

            if seguir == "salir":
                return 0


def _guardar(clave: str, valor) -> None:
    from .modos import guardar_ajustes, leer_ajustes

    datos = leer_ajustes()
    datos[clave] = valor

    try:
        guardar_ajustes(datos)
    except OSError:
        pass


def run(argv=None) -> int:
    try:
        import curses
    except ImportError:  # Windows without windows-curses: fall back to the line CLI
        from .repl import main as cli

        return cli(argv)

    import os

    from .modos import leer_ajustes, modo_guardado, resolver
    from .repl import Sesion
    from . import idioma

    idioma.cargar()

    ap = argparse.ArgumentParser(prog="gravity", description="Gravity in the terminal")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--modo", default=None,
                    help="auto (default), preguntar, plan, lectura or bypass")
    ap.add_argument("--tema", choices=list(TEMAS), default=None)
    ap.add_argument("--esfuerzo", choices=list(ESFUERZOS), default=None)
    args = ap.parse_args(argv)

    try:
        modo = resolver(args.modo) if args.modo else modo_guardado()
    except KeyError:
        print(t(f"no conozco el modo «{args.modo}»", f"no mode called “{args.modo}”"),
              flush=True)
        return 2

    ajustes = leer_ajustes()
    esfuerzo = args.esfuerzo or ajustes.get("esfuerzo")
    esfuerzo = esfuerzo if esfuerzo in ESFUERZOS else "medio"
    charla = Charla()
    sesion = Sesion(args.weights, out=charla, err=charla, color=False, modo=modo,
                    preguntable=True, max_tokens=ESFUERZOS[esfuerzo])
    carpeta = os.getcwd()
    es_casa = os.path.realpath(carpeta) == os.path.realpath(os.path.expanduser("~"))
    os.environ.setdefault("ESCDELAY", "25")  # make Esc respond immediately

    def dentro(pantalla) -> int:
        try:
            curses.use_default_colors()
        except curses.error:
            pass

        tema = args.tema or ajustes.get("tema")
        tui = Tui(pantalla, sesion, charla, tema if tema in TEMAS else "oscuro")
        tui.esfuerzo = esfuerzo

        if tema not in TEMAS:
            _guardar("tema", tui.elegir_tema())

        if ajustes.get("idioma") not in IDIOMAS:
            _guardar("idioma", tui.elegir_idioma())

        if not ajustes.get("avisado"):
            tui.avisos()
            _guardar("avisado", True)

        if carpeta not in ajustes.get("confianza", []):
            if not tui.confiar(carpeta, es_casa):
                return 1

            if not es_casa:
                _guardar("confianza", [*leer_ajustes().get("confianza", []), carpeta])

        tui.e = aplicar_tema(pantalla, tui.tema)
        sesion._confirmar = tui.confirmar

        if sesion.auto is not None:
            sesion.auto.confirmar = tui.confirmar

        return tui.bucle()

    import locale

    locale.setlocale(locale.LC_ALL, "")  # without this ncurses draws "?" instead of █ and ❯

    try:
        return curses.wrapper(dentro)
    except KeyboardInterrupt:  # Ctrl+C on the first-run screens
        return 0
    finally:
        sesion.out = sesion.err = sys.stdout   # output on close goes to stdout, outside curses
        sesion.cerrar()


def main(argv=None) -> int:
    return run(argv)


if __name__ == "__main__":
    raise SystemExit(main())
