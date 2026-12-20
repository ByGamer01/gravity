"""Spanish conversations for training Gravity, written by another AI (Mistral Vibe or Antigravity).

    python scripts/conversar.py --ai vibe --out data/chat/mistral.txt --calls 5000 --threads 6
    python scripts/conversar.py --ai agy --kind voice --out data/chat/voz.txt

Each call requests a handful of conversations of one kind (`--kind`; by default a random
kind on every call) on a random topic:

  voice     home assistant: timers, cooking, quick questions…
  code      programming: python, bash, javascript, sql, git, debugging…
  commands  the Linux, macOS and Raspberry Pi OS terminal
  computer  using the computer: settings, files, shortcuts, automation

Corpus format: turns start with `<usuario> ` or `<gravity> ` (a turn runs until the next
marker, so code blocks fit) and a blank line separates conversations. A conversation is
kept only if it starts with the user, alternates turns and is not a duplicate; everything
else is discarded. The file is written incrementally, and the run stops by itself after
20 failed calls in a row (quota exhausted).

Check the terms of use of the text generator before publishing the output.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

TEMAS = {
    "voice": [
        "temporizadores y alarmas", "recordatorios y listas de la compra",
        "luces y enchufes de casa", "calefacción y persianas", "recetas y dudas de cocina",
        "conversiones de unidades", "cálculos rápidos", "ortografía y significado de palabras",
        "dudas de historia y geografía", "ciencia explicada fácil",
        "consejos de salud básicos (sin diagnosticar)", "planificar el día", "música y radio",
        "chistes y adivinanzas", "charla casual y saludos", "ayuda con el móvil",
        "redactar un mensaje corto", "resumir una idea", "deportes y ejercicio",
        "plantas y jardín", "mascotas", "viajes y transporte",
        "dinero y ahorro (sin recomendar inversiones)", "niños y deberes",
        "cuando el usuario se equivoca o corrige al asistente",
        "peticiones que el asistente no puede hacer", "preguntas ambiguas que piden aclarar",
    ],
    "code": [
        "python: listas, diccionarios y bucles", "python: leer y escribir ficheros",
        "python: errores y excepciones", "python: funciones y clases sencillas",
        "python: scripts que automatizan algo", "bash: scripts cortos",
        "javascript en el navegador", "node.js básico", "sql: consultas select, join y group by",
        "git: commits, ramas y deshacer cambios", "leer un traceback y arreglar el fallo",
        "expresiones regulares", "json y csv", "peticiones http con python",
        "c básico para microcontroladores", "gpio de la raspberry pi con python",
        "explicar qué hace un trozo de código", "optimizar un bucle lento",
        "escribir un test pequeño", "cuando el código del usuario tiene un bug sutil",
    ],
    "commands": [
        "moverse por carpetas y ver ficheros", "copiar, mover y borrar con cuidado",
        "buscar ficheros y texto", "permisos y propietarios", "procesos: ver, parar y prioridades",
        "espacio en disco y memoria", "red: ip, ping, puertos y wifi",
        "ssh y copiar ficheros entre máquinas", "instalar paquetes con apt y brew",
        "servicios con systemd", "tareas programadas con cron", "comprimir y descomprimir",
        "variables de entorno y el PATH", "tuberías y redirecciones", "logs del sistema",
        "la raspberry pi: temperatura, gpio y arranque", "usuarios y sudo",
        "comandos peligrosos y cómo evitarlos",
    ],
    "computer": [
        "ajustes de pantalla, sonido y bluetooth", "organizar ficheros y carpetas",
        "atajos de teclado en macos y linux", "copias de seguridad", "liberar espacio",
        "el ordenador va lento", "conectar impresoras y periféricos",
        "automatizar tareas repetitivas con un script", "capturas de pantalla y grabar la pantalla",
        "contraseñas y seguridad básica", "actualizar el sistema",
        "instalar y desinstalar programas", "configurar la wifi",
        "usar la raspberry pi con escritorio", "pasos para hacer algo en el navegador",
        "pedir al asistente que haga una tarea en el ordenador por pasos",
    ],
}

COMUN = """No uses herramientas ni crees archivos: responde solo con texto.
Escribe {n} conversaciones distintas en español de España entre un usuario y Gravity, un \
asistente pequeño que funciona sin internet en una Raspberry Pi o en el ordenador del \
usuario. Tema: {tema}.
Formato exacto y nada más:
- Cada turno empieza en una línea nueva por "<usuario> " o "<gravity> ", alternando y \
empezando por el usuario.
- Un turno puede ocupar varias líneas (por ejemplo, un bloque de código); sigue hasta el \
siguiente "<usuario> " o "<gravity> ".
- Entre una conversación y la siguiente, una línea que solo tenga "===".
- Entre 1 y 4 intercambios por conversación. El usuario habla natural, a veces con errores \
o de forma coloquial.
- Gravity nunca se inventa datos en tiempo real (tiempo, noticias, horarios, precios): dice \
que no tiene conexión.
- Si algo es peligroso o irreversible, Gravity avisa antes y da la opción segura. Si la \
petición es ambigua, pide que se la aclaren.
"""

ESTILO = {
    "voice": "- Gravity habla como un altavoz inteligente: breve (una o dos frases), en "
             "minúsculas, cercano y útil.",
    "code": "- Gravity explica en una o dos frases y da código correcto y corto, listo para "
            "copiar. Si hay un fallo, dice cuál es y lo arregla.",
    "commands": "- Gravity da el comando exacto (Linux, macOS o Raspberry Pi OS, según "
                "pregunten), explica qué hace en una frase y avisa antes de cualquier comando "
                "que borre o cambie algo importante.",
    "computer": "- Gravity da pasos concretos y numerados para hacerlo en el ordenador, o un "
                "script corto si se puede automatizar. No dice haber hecho cosas que no puede "
                "hacer él mismo.",
}

TURNO = re.compile(r"^<(usuario|gravity)> \S")
SEPARADOR = re.compile(r"^\s*===+\s*$", re.M)


def conversaciones(texto: str) -> list[str]:
    """The well-formed conversations in a reply, each ending in a blank line.

    Conversations are split on `===` lines, or on blank lines when the reply has none.
    """
    buenas = []
    bloques = SEPARADOR.split(texto) if SEPARADOR.search(texto) else re.split(r"\n\s*\n", texto)

    for bloque in bloques:
        turnos = []

        for linea in bloque.strip("\n").splitlines():
            m = TURNO.match(linea.strip())

            if m:
                turnos.append([m.group(1), linea.strip()])
            elif turnos:
                turnos[-1][1] += "\n" + linea.rstrip()  # the turn goes on: code, steps…
            elif linea.strip():
                break  # text before the first turn ("aquí tienes…"): drop the block
        else:
            quien = [q for q, _ in turnos]
            alterna = all(q == ("usuario", "gravity")[i % 2] for i, q in enumerate(quien))

            if len(turnos) >= 2 and len(turnos) % 2 == 0 and alterna:
                buenas.append("\n".join(t.strip("\n") for _, t in turnos) + "\n\n")

    return buenas


def peticion(tipo: str, tema: str, n: int) -> str:
    return COMUN.format(n=n, tema=tema) + ESTILO[tipo]


def orden(
    ia: str, peticion: str, modelo: str | None = None, pensar: str | None = None
) -> list[str]:
    if ia == "vibe":
        # no tools and a single turn: plain text only
        extra = ["--thinking", pensar] if pensar else []
        return ["vibe", "-p", peticion, "--max-turns", "1", "--output", "text",
                "--enabled-tools", "none", "--model", modelo or "mistral-5-0-flash", *extra]

    return [
        "agy", "--print-timeout", "180s", "--sandbox", "--effort", "low",
        "--output-format", "json", f"-p={peticion}",
    ]


def llamar(
    texto: str, carpeta: str, ia: str = "agy", modelo: str | None = None,
    pensar: str | None = None,
) -> str:
    salida = subprocess.run(
        orden(ia, texto, modelo, pensar), cwd=carpeta, capture_output=True, text=True,
        timeout=600)

    if ia == "vibe":
        return salida.stdout

    return json.loads(salida.stdout).get("response", "")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--calls", dest="llamadas", type=int, default=500)
    ap.add_argument("--per-call", dest="por_llamada", type=int, default=15,
                    help="conversations requested per call")
    ap.add_argument("--threads", dest="hilos", type=int, default=4)
    ap.add_argument("--ai", dest="ia", choices=["agy", "vibe"], default="agy",
                    help="who writes: Antigravity or Mistral Vibe")
    ap.add_argument("--model", dest="modelo", default=None,
                    help="vibe model alias (default: mistral-5-0-flash)")
    ap.add_argument("--thinking", dest="pensar", default=None,
                    help="vibe thinking level: off, low, medium, high, xhigh or max")
    ap.add_argument("--kind", dest="tipo", choices=["all", *TEMAS], default="all",
                    help="what the conversations are about (default: a random kind per call)")

    # carpeta: the AI works in an empty folder, away from the repo
    args = ap.parse_args(argv)
    out = Path(args.out).expanduser()
    vistas = set(out.read_text(encoding="utf-8").split("\n\n")) if out.exists() else set()
    candado = threading.Lock()
    fallos = [0]
    carpeta = tempfile.mkdtemp(prefix="conversar-")

    def una(i: int) -> None:
        if fallos[0] >= 20:  # quota exhausted or CLI down: stop hammering it
            return

        tipo = random.choice(list(TEMAS)) if args.tipo == "all" else args.tipo

        try:
            texto = peticion(tipo, random.choice(TEMAS[tipo]), args.por_llamada)
            nuevas = conversaciones(llamar(texto, carpeta, args.ia, args.modelo, args.pensar))
        except Exception as e:  # one failed call does not stop the rest
            with candado:
                fallos[0] += 1
                print(f"llamada {i}: {type(e).__name__}", flush=True)

            return

        with candado:
            fallos[0] = 0 if nuevas else fallos[0] + 1
            nuevas = [c for c in nuevas if c.strip() not in vistas]
            vistas.update(c.strip() for c in nuevas)

            with out.open("a", encoding="utf-8") as f:
                f.writelines(nuevas)

            print(f"llamada {i} ({tipo}): +{len(nuevas)} (total {len(vistas)})", flush=True)

    with ThreadPoolExecutor(args.hilos) as pool:
        list(pool.map(una, range(args.llamadas)))

    print("PARADO por fallos seguidos" if fallos[0] >= 20 else "TERMINADO", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
