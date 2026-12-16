"""Score a checkpoint on text: bits per byte, which is perplexity's honest cousin."""

from __future__ import annotations

import argparse
import json

import numpy as np

from . import model as M
from .backend import xp
from .data import find_texts, to_array
from .cuant import tipo_pedido
from .io import describe, load, resolve_weights


def bpb(params, cfg, data, n_windows=8, batch=4):
    """Mean cross-entropy in bits per byte over windows spread across `data`."""
    ctx = cfg["ctx"]
    span = ctx * batch
    stride = max(len(data) // max(n_windows, 1), span)
    losses = []

    for w in range(n_windows):
        start = w * stride
        seg = data[start : start + span + 1]

        if len(seg) < ctx + 2:
            break

        rows = min(batch, (len(seg) - 1) // ctx)
        xs, ys = [], []

        for i in range(rows):
            a = i * ctx
            xs.append(seg[a : a + ctx])
            ys.append(seg[a + 1 : a + 1 + ctx])

        x = xp.asarray(np.stack(xs))
        y = xp.asarray(np.stack(ys))
        loss, _, _ = M.forward(params, cfg, x, y)
        losses.append(float(loss))

    if not losses:
        return float("nan")

    return float(np.mean(losses)) / float(np.log(2.0))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="gravity.eval", description=__doc__)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--data", nargs="+", default=["data/seed"])
    ap.add_argument("--windows", type=int, default=8)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    args.weights = str(resolve_weights(args.weights))
    params, cfg, meta = load(args.weights, cuant=tipo_pedido())
    report = {"weights": str(args.weights), "config": describe(cfg),
              "checkpoint": {k: meta[k] for k in ("val_bpb", "steps", "tokens_seen") if k in meta},
              "files": {}}

    for f in find_texts(args.data):
        raw = f.read_bytes()

        if len(raw) < cfg["ctx"] + 2:
            continue

        report["files"][str(f)] = bpb(params, cfg, to_array(raw), args.windows)

    if report["files"]:
        report["mean_bpb"] = float(np.mean(list(report["files"].values())))
        report["perplexity_per_byte"] = 2 ** report["mean_bpb"]

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    print(f"{report['config']} | {report['weights']}")

    if report["checkpoint"].get("val_bpb"):
        print(f"checkpoint val: {report['checkpoint']['val_bpb']:.3f} bits/byte")

    for name, value in report["files"].items():
        print(f"  {value:6.3f} bits/byte  {name}")

    if report["files"]:
        print(f"  {report['mean_bpb']:6.3f} bits/byte  mean  "
              f"(2^{report['mean_bpb']:.1f} = {report['perplexity_per_byte']:.0f} per byte)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
