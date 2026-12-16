"""Measure what a checkpoint costs and how fast it writes.

    python -m gravity.bench --weights weights/gravity.npz
"""

from __future__ import annotations

import argparse
import json
import platform
import resource
import time

import numpy as np
from pathlib import Path

from . import model as M
from .backend import describe_backend as backend_name
from .cuant import tipo_pedido
from .io import describe, load, resolve_weights
from .tokenizer import encode


def peak_rss_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes, Linux kilobytes
    return usage / (1024 * 1024) if platform.system() == "Darwin" else usage / 1024


def bench(weights, tokens=48, prompt="Hola"):
    t_load = time.perf_counter()
    params, cfg, meta = load(weights, cuant=tipo_pedido())
    load_s = time.perf_counter() - t_load
    ids = [int(i) for i in encode(prompt + "\n")]
    t0 = time.perf_counter()
    produced = sum(1 for _ in M.sample_stream(params, cfg, ids, tokens, 0.8, 40, seed=0))
    elapsed = time.perf_counter() - t0
    # count from the loaded shapes: M.n_params builds a full float model and would pollute
    # the measured RAM
    n = int(sum(int(np.prod(v.shape)) for v in params.values()))
    return {
        "weights": str(weights),
        "config": describe(cfg),
        "params": n,
        "file_kb": round(Path(weights).stat().st_size / 1024, 1),
        "bytes_per_param": round(Path(weights).stat().st_size / n, 3),
        "checkpoint_bpb": meta.get("val_bpb"),
        "backend": backend_name(),
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
        "load_seconds": round(load_s, 3),
        "generated_bytes": produced,
        "seconds": round(elapsed, 3),
        "bytes_per_second": round(produced / elapsed, 2) if elapsed else None,
        "peak_rss_mb": round(peak_rss_mb(), 1),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(prog="gravity.bench", description=__doc__)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--tokens", type=int, default=48)
    ap.add_argument("--prompt", default="Hola")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    args.weights = str(resolve_weights(args.weights))
    out = bench(args.weights, args.tokens, args.prompt)

    if args.json:
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return 0

    for k, v in out.items():
        print(f"{k:20s} {v}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
