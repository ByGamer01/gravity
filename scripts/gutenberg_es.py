"""Public-domain books in Spanish (Project Gutenberg, via Gutendex).

    python scripts/gutenberg_es.py                     # -> data/gutenberg-es/
    python scripts/gutenberg_es.py --pages 20

Gravity's exam is the last 64 kB of `data/mixto` (the end of Don Quixote).
Gutenberg contains Don Quixote, so any book containing a piece of that exam is
discarded: otherwise the model would study the answers and its `val_bpb`
would no longer be comparable with the published model's.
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
# Gutendex answers 403 to urllib's default user agent.
CABECERAS = {"User-Agent": "Mozilla/5.0 (compatible; gravity-dataset/1.0)"}


def abrir(url: str, timeout: int):
    return urllib.request.urlopen(urllib.request.Request(url, headers=CABECERAS), timeout=timeout)


def muestras_del_examen(n=40, largo=120) -> list[str]:
    """Exam snippets that give a book away if they appear in it."""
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
    ap.add_argument("--pages", dest="paginas", type=int, default=30,
                    help="Gutendex pages of 32 books each")
    ap.add_argument("--out", default=str(RAIZ / "data" / "gutenberg-es"))
    ap.add_argument("--language", dest="idioma", default="es", help="es or en")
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
        except Exception as exc:  # noqa: BLE001 — no network or API down: report it and continue
            print("no pude pedir", url, "->", exc)
            break

        libros += datos.get("results", [])

        if not datos.get("next"):
            break

    print("libros encontrados:", len(libros))

    total, fuera = 0, []

    for libro in libros:
        fmt = (libro["formats"].get("text/plain; charset=utf-8")
               or libro["formats"].get("text/plain"))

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
