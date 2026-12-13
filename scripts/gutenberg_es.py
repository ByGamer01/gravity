"""Libros en español de dominio público (Project Gutenberg, vía Gutendex).

    python scripts/gutenberg_es.py                     # -> data/gutenberg-es/
    python scripts/gutenberg_es.py --paginas 20

El examen de Gravity son los últimos 64 kB de `data/mixto` (el final del
Quijote). Gutenberg tiene el Quijote, así que cualquier libro que contenga un
trozo de ese examen se descarta: si no, el modelo estudiaría las respuestas y
el `val_bpb` dejaría de compararse con el del modelo publicado.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
HDR = re.compile(r"\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.S | re.I)
FTR = re.compile(r"\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG EBOOK.*", re.S | re.I)
EXAMEN_BYTES = 65536
# Gutendex responde 403 al agente por defecto de urllib.
CABECERAS = {"User-Agent": "Mozilla/5.0 (compatible; gravity-dataset/1.0)"}


def abrir(url: str, timeout: int):
    return urllib.request.urlopen(urllib.request.Request(url, headers=CABECERAS), timeout=timeout)


def muestras_del_examen(n=40, largo=120) -> list[str]:
    """Trozos del examen que, si aparecen en un libro, lo delatan."""
    sys.path.insert(0, str(RAIZ))
    from gravity.data import read_bytes

    cola = read_bytes(RAIZ / "data" / "mixto")[-EXAMEN_BYTES:].decode("utf-8", "replace")
    plano = " ".join(cola.split())
    paso = max((len(plano) - largo) // n, 1)
    return [plano[i:i + largo] for i in range(paso, len(plano) - largo, paso)][:n]


def contaminado(texto: str, muestras: list[str]) -> bool:
    plano = " ".join(texto.split())
    return any(m in plano for m in muestras)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paginas", type=int, default=30, help="páginas de 32 libros de Gutendex")
    ap.add_argument("--out", default=str(RAIZ / "data" / "gutenberg-es"))
    ap.add_argument("--idioma", default="es", help="es o en")
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    muestras = muestras_del_examen()
    print(f"{len(muestras)} trozos del examen para detectar contaminación")

    libros = []
    for pagina in range(1, args.paginas + 1):
        url = f"https://gutendex.com/books/?languages={args.idioma}&copyright=false&page={pagina}"
        try:
            with abrir(url, 60) as r:
                datos = json.load(r)
        except Exception as exc:  # noqa: BLE001 — sin red o API caída: se dice y se sigue
            print("no pude pedir", url, "->", exc)
            break
        libros += datos.get("results", [])
        if not datos.get("next"):
            break
    print("libros encontrados:", len(libros))

    total, fuera = 0, []
    for libro in libros:
        fmt = libro["formats"].get("text/plain; charset=utf-8") or libro["formats"].get("text/plain")
        if not fmt:
            continue
        destino = out / f"{libro['id']}.txt"
        if destino.exists():
            total += destino.stat().st_size
            continue
        try:
            with abrir(fmt, 90) as r:
                crudo = r.read().decode("utf-8", "replace")
        except Exception:  # noqa: BLE001
            continue
        texto = FTR.sub("", HDR.sub("", crudo)).replace("\r\n", "\n").strip()
        if len(texto) < 20_000:
            continue
        if "quijote" in libro.get("title", "").lower() or contaminado(texto, muestras):
            fuera.append(libro.get("title", libro["id"]))
            continue
        destino.write_text(texto + "\n", encoding="utf-8")
        total += destino.stat().st_size
    print(f"guardados {total/1e6:.1f} MB en {out}")
    print(f"descartados por contener el examen o ser el Quijote: {fuera}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
