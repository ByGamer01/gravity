"""Build a Dart corpus to teach Gravity the language.

A cleanly licensed source already present locally: the **Dart SDK** and the
**Flutter framework**, both BSD-3-Clause, plus the packages in
`flutter/packages`. No proprietary code: a file from anywhere else is not
included.

    python scripts/corpus_dart.py                 # uses ~/flutter
    python scripts/corpus_dart.py --root ~/flutter --out data/dart

The train/validation split is **per file and stable** (hash of the name), not
per chunk: validation is never the continuation of a line the model has
already seen.

License headers are stripped (all 3,382 files share them and they would
swamp the corpus), as are generated files (`.g.dart`, `.freezed.dart`).
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

SKIP_SUFFIX = (".g.dart", ".freezed.dart", ".mocks.dart", ".g2.dart")
SKIP_PARTS = ("/build/", "/.dart_tool/", "/test/generated")


def limpia(texto: str) -> str:
    """Strip the license header at the top of every SDK file."""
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
    ap.add_argument("--val-percent", dest="val_porcentaje", type=float, default=2.0)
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

            if f.stat().st_size > 400_000:  # huge files: noise, not language
                continue

            ficheros.append(f)

    tren, val, bytes_tren, bytes_val = [], [], 0, 0

    for f in ficheros:
        texto = limpia(f.read_text(encoding="utf-8", errors="replace"))

        if len(texto) < 500:
            continue

        # stable split by path relative to the root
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
