"""How much RAM and speed each Gravity size costs.

Data does NOT change the model size: size is set by `d_model`, `n_layer` and
the MLP width. What data changes is the quality at that size. This script
measures the other half of the decision, the part that can be measured
without training: parameters, bytes on disk, peak RAM and bytes per second
when generating.

Each case is measured in **two processes**: one builds the model and saves it
(its RAM does not count, it is training RAM), and another only loads the
`.npz` and generates, which is what a Raspberry Pi does at startup. So the RAM
in the table is the cost of using Gravity, not of building it.

    python scripts/medir_tamanos.py
    python scripts/medir_tamanos.py --bytes 8     # faster sweep
"""

from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# (name, d_model, n_layer, d_ff, n_head)
CASOS = [
    ("0,6 M (el de hoy)", 128, 3, 512, 4),
    ("3 M", 256, 6, 1024, 8),
    ("6 M", 320, 6, 1280, 8),
    ("12 M", 384, 8, 1536, 8),
    ("30 M", 512, 10, 2048, 8),
    ("50 M", 576, 12, 2304, 8),
]

TMP = Path("/tmp/gravity-tamano.npz")


def pico_mb() -> float:
    divisor = 1024 * 1024 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / divisor


# --------------------------------------------------------------------------- #
# process 2: only load and generate (what the Raspberry Pi does)
# --------------------------------------------------------------------------- #
def escribir(nbytes: int) -> int:
    import time

    import numpy as np

    from gravity import model as M
    from gravity.io import load
    from gravity.tokenizer import encode

    params, cfg, _ = load(TMP)
    prompt = encode("En un lugar de la Mancha")
    t0 = time.time()
    out = M.sample(params, cfg, prompt, max_new_tokens=nbytes, seed=1)
    dt = time.time() - t0
    escrito = int(np.asarray(out).reshape(-1).size) - len(prompt)
    print(json.dumps({"ram_mb": pico_mb(), "bytes_s": escrito / dt if dt else None}))
    return 0


# --------------------------------------------------------------------------- #
# process 1: build and save
# --------------------------------------------------------------------------- #
def crear(d_model, n_layer, d_ff, n_head) -> int:
    from gravity import model as M
    from gravity.io import save

    cfg = dict(M.DEFAULTS, d_model=d_model, n_layer=n_layer, d_ff=d_ff, n_head=n_head, ctx=128)
    save(TMP, M.init_params(cfg, seed=0), cfg, meta={"name": "gravity"})
    print(json.dumps({"params": M.n_params(cfg), "kb": TMP.stat().st_size / 1024}))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bytes", type=int, default=32, help="bytes to generate per case")
    ap.add_argument("--create", dest="crear", nargs=4, type=int, help=argparse.SUPPRESS)
    ap.add_argument("--write", dest="escribir", type=int, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    if args.crear:
        return crear(*args.crear)

    if args.escribir:
        return escribir(args.escribir)

    base = subprocess.run(
        [sys.executable, "-c",
         "import resource,sys;sys.path.insert(0,'.');import numpy;from gravity import model;"
         "print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss"
         "/(1024*1024 if sys.platform=='darwin' else 1024))"],
        capture_output=True, text=True, check=True)
    suelo = float(base.stdout.strip().splitlines()[-1])

    print(f"{'caso':<20}{'params':>12}{'disco':>9}{'RAM pico':>10}{'bytes/s':>9}")
    print(f"{'solo Python+NumPy':<20}{'-':>12}{'-':>9}{suelo:>9.0f}M{'-':>9}")

    for nombre, dm, nl, dff, nh in CASOS:
        creado = subprocess.run(
            [sys.executable, __file__, "--create", str(dm), str(nl), str(dff), str(nh)],
            capture_output=True, text=True, check=True)
        info = json.loads(creado.stdout.strip().splitlines()[-1])
        escrito = subprocess.run([sys.executable, __file__, "--write", str(args.bytes)],
                                 capture_output=True, text=True, check=True)
        res = json.loads(escrito.stdout.strip().splitlines()[-1])
        print(f"{nombre:<20}{info['params']:>12,}{info['kb']:>8.0f}k"
              f"{res['ram_mb']:>9.0f}M{res['bytes_s']:>9.0f}")

    print("\nRAM = pico del proceso que solo carga y escribe (Linux/macOS).")
    print("Disco = int8 con una escala por tensor; en RAM se desquantiza a float32.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
