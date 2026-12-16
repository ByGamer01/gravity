"""Conversaciones de asistente de voz en español, escritas por otra IA (Antigravity o Mistral).

    python scripts/conversar.py --out ~/gravity-checkpoints/voz-agy.txt --llamadas 2000 --hilos 4
    python scripts/conversar.py --ia vibe --out ~/gravity-checkpoints/voz-agy.txt   # con Mistral Vibe

Cada llamada a `agy -p` (o `vibe -p`) pide un puñado de conversaciones sobre un tema al azar
(casa, cocina, recordatorios, dudas rápidas…) en el formato del corpus:
`<usuario> …` / `<gravity> …`, una línea en blanco entre conversaciones. Una
conversación solo se queda si empieza por el usuario, alterna turnos y no se
repite; lo demás se descarta. El fichero se va escribiendo, así que se puede
cortar cuando se quiera.

Ojo con los términos de uso de quien genera el texto antes de publicarlo.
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

TEMAS = [
    "temporizadores y alarmas", "recordatorios y listas de la compra", "luces y enchufes de casa",
    "calefacción y persianas", "recetas y dudas de cocina", "conversiones de unidades",
    "cálculos rápidos", "ortografía y significado de palabras", "dudas de historia y geografía",
    "ciencia explicada fácil", "consejos de salud básicos (sin diagnosticar)", "planificar el día",
    "música y radio", "chistes y adivinanzas", "charla casual y saludos", "ayuda con el móvil",
    "pequeños problemas de programación en python", "comandos de terminal", "automatizar tareas",
    "redactar un mensaje corto", "resumir una idea", "deportes y ejercicio", "plantas y jardín",
    "mascotas", "viajes y transporte", "dinero y ahorro (sin recomendar inversiones)",
    "niños y deberes", "cuando el usuario se equivoca o corrige al asistente",
    "peticiones que el asistente no puede hacer", "preguntas ambiguas que piden aclarar",
]

PETICION = """No uses herramientas ni crees archivos: responde solo con texto.
Escribe {n} conversaciones distintas en español de España entre un usuario y Gravity, un \
asistente de voz pequeño que funciona sin internet en una Raspberry Pi (como un altavoz \
inteligente). Tema: {tema}.
Reglas:
- Formato exacto y nada más: cada turno en su línea, empezando por "<usuario> " o "<gravity> ", \
alternando y empezando por el usuario; una línea en blanco entre conversaciones.
- Entre 1 y 4 intercambios por conversación. El usuario habla natural, a veces con errores o \
de forma coloquial.
- Gravity responde breve (una o dos frases), en minúsculas, cercano y útil.
- Gravity nunca se inventa datos en tiempo real (tiempo, noticias, horarios, precios): dice que \
no tiene conexión para saberlo. Si algo es peligroso o no puede hacerlo, lo dice claro.
- Si la pregunta es ambigua, Gravity pide que se la aclaren."""

TURNO = re.compile(r"^<(usuario|gravity)> \S")


def conversaciones(texto: str) -> list[str]:
    """Las conversaciones bien formadas de una respuesta, cada una terminada en línea en blanco."""
    buenas = []
    for bloque in re.split(r"\n\s*\n", texto.strip()):
        lineas = [l.strip() for l in bloque.strip().splitlines() if l.strip()]
        quien = [TURNO.match(l) and TURNO.match(l).group(1) for l in lineas]
        alterna = all(q == ("usuario" if i % 2 == 0 else "gravity") for i, q in enumerate(quien))
        if len(lineas) >= 2 and len(lineas) % 2 == 0 and alterna:
            buenas.append("\n".join(lineas) + "\n\n")
    return buenas


def orden(ia: str, peticion: str) -> list[str]:
    if ia == "vibe":
        return ["vibe", "-p", peticion, "--max-turns", "1", "--output", "text"]
    return ["agy", "--print-timeout", "180s", "--sandbox", "--effort", "low", "--output-format", "json",
            f"-p={peticion}"]


def llamar(tema: str, n: int, carpeta: str, ia: str = "agy") -> str:
    salida = subprocess.run(orden(ia, PETICION.format(n=n, tema=tema)),
                            cwd=carpeta, capture_output=True, text=True, timeout=240)
    return salida.stdout if ia == "vibe" else json.loads(salida.stdout).get("response", "")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--llamadas", type=int, default=500)
    ap.add_argument("--por-llamada", type=int, default=20, help="conversaciones pedidas en cada llamada")
    ap.add_argument("--hilos", type=int, default=4)
    ap.add_argument("--ia", choices=["agy", "vibe"], default="agy", help="quién escribe: Antigravity o Mistral Vibe")
    args = ap.parse_args(argv)

    out = Path(args.out).expanduser()
    vistas = set(out.read_text(encoding="utf-8").split("\n\n")) if out.exists() else set()
    candado = threading.Lock()
    fallos = [0]
    carpeta = tempfile.mkdtemp(prefix="conversar-")  # la IA trabaja en una carpeta vacía, lejos del repo

    def una(i: int) -> None:
        if fallos[0] >= 20:  # cuota agotada o la CLI caída: no seguir golpeando
            return
        try:
            nuevas = conversaciones(llamar(random.choice(TEMAS), args.por_llamada, carpeta, args.ia))
        except Exception as e:  # una llamada mala no para las demás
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
            print(f"llamada {i}: +{len(nuevas)} (total {len(vistas)})", flush=True)

    with ThreadPoolExecutor(args.hilos) as pool:
        list(pool.map(una, range(args.llamadas)))
    print("PARADO por fallos seguidos" if fallos[0] >= 20 else "TERMINADO", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
