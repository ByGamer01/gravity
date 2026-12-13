"""Construye un corpus de Dart para enseñarle a Gravity el idioma.

Fuente limpia de licencia y ya presente en la máquina: el **SDK de Dart** y el
**framework de Flutter**, ambos BSD-3-Clause, más los paquetes de
`flutter/packages`. Nada de código propietario: si un fichero viene de otro
sitio, no entra.

    python scripts/corpus_dart.py                 # usa ~/flutter
    python scripts/corpus_dart.py --root ~/flutter --out data/dart

La separación entre entrenamiento y validación es **por fichero y estable**
(hash del nombre), no por trozos: así la validación nunca es la continuación
de una línea que el modelo ya vio.

Se quitan las cabeceras de licencia (las comparten los 3.382 ficheros y se
comerían el corpus) y los ficheros generados (`.g.dart`, `.freezed.dart`).
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

SKIP_SUFFIX = (".g.dart", ".freezed.dart", ".mocks.dart", ".g2.dart")
SKIP_PARTS = ("/build/", "/.dart_tool/", "/test/generated")


def limpia(texto: str) -> str:
    """Quita la cabecera de licencia que abre cada fichero del SDK."""
    lineas = texto.splitlines()
    i = 0
    while i < len(lineas) and lineas[i].lstrip().startswith("//"):
        i += 1
    cabecera = "\n".join(lineas[:i]).lower()
    if "copyright" in cabecera or "bsd" in cabecera or "license" in cabecera:
        lineas = lineas[i:]
    return "\n".join(lineas).strip("\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=str(Path.home() / "flutter"))
    ap.add_argument("--out", default="data/dart")
    ap.add_argument("--val-porcentaje", type=float, default=2.0)
    args = ap.parse_args(argv)

    raiz = Path(args.root).expanduser()
    if not raiz.exists():
        raise SystemExit(f"no encuentro {raiz}; pasa --root")

    ficheros = []
    for carpeta in ("bin/cache/dart-sdk/lib", "packages"):
        for f in sorted((raiz / carpeta).rglob("*.dart")):
            ruta = str(f)
            if f.name.endswith(SKIP_SUFFIX) or any(p in ruta for p in SKIP_PARTS):
                continue
            if f.stat().st_size > 400_000:  # ficheros monstruo: ruido, no idioma
                continue
            ficheros.append(f)

    tren, val, bytes_tren, bytes_val = [], [], 0, 0
    for f in ficheros:
        texto = limpia(f.read_text(encoding="utf-8", errors="replace"))
        if len(texto) < 500:
            continue
        # separación estable por nombre relativo a la raíz
        marca = hashlib.blake2b(str(f.relative_to(raiz)).encode(), digest_size=8).digest()
        es_val = (int.from_bytes(marca, "big") % 1000) < args.val_porcentaje * 10
        if es_val:
            val.append(texto)
            bytes_val += len(texto.encode())
        else:
            tren.append(texto)
            bytes_tren += len(texto.encode())

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "train.txt").write_text("\n\n".join(tren), encoding="utf-8")
    (out / "val.txt").write_text("\n\n".join(val), encoding="utf-8")

    total = bytes_tren + bytes_val
    print(f"ficheros leídos  : {len(ficheros)}")
    print(f"entrenamiento    : {len(tren)} ficheros, {bytes_tren/1e6:.1f} MB")
    print(f"validación       : {len(val)} ficheros, {bytes_val/1e6:.1f} MB")
    print(f"total            : {total/1e6:.1f} MB  ->  {out}/train.txt y {out}/val.txt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
