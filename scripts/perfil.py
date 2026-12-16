"""Where does the time in a training step go? cProfile over a few steps.

    python scripts/perfil.py --batch 24
    GRAVITY_BACKEND=cupy python scripts/perfil.py --batch 256 --d-model 384
"""

from __future__ import annotations

import argparse
import cProfile
import pstats
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as onp  # noqa: E402

from gravity import model as M  # noqa: E402
from gravity.backend import describe_backend, xp  # noqa: E402
from gravity.optim import AdamW  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--ctx", type=int, default=128)
    ap.add_argument("--d-model", dest="d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--steps", dest="pasos", type=int, default=3)
    ap.add_argument("--experts", dest="expertos", type=int, default=8)
    a = ap.parse_args(argv)
    cfg = dict(M.DEFAULTS, vocab=256, ctx=a.ctx, d_model=a.d, d_ff=4 * a.d, n_layer=a.layers,
               n_head=4, arch="k3", kda_heads=max(a.d // 32, 4), kda_dim=32, moe=1,
               n_experts=a.expertos, moe_topk=2, d_latent=max(a.d // 4, 48),
               d_ff_expert=max(a.d // 2, 96), d_ff_shared=2 * a.d, moe_balance=0.01)
    params = M.init_params(cfg, 0)

    if xp is not onp:
        params = {k: xp.asarray(v) for k, v in params.items()}

    opt = AdamW(params)
    rng = onp.random.default_rng(0)
    x = xp.asarray(rng.integers(0, 256, (a.batch, a.ctx)))
    y = xp.asarray(rng.integers(0, 256, (a.batch, a.ctx)))

    def paso():
        _, g = M.loss_and_grads(params, cfg, x, y)
        opt.step(params, g)

        if xp is not onp:
            xp.cuda.Stream.null.synchronize()

    paso()  # warm up (GPU kernel compilation)
    t0 = time.perf_counter()
    perfil = cProfile.Profile()
    perfil.enable()

    for _ in range(a.pasos):
        paso()

    perfil.disable()
    dt = (time.perf_counter() - t0) / a.pasos
    print(f"{describe_backend()} | {M.n_params(cfg):,} params | batch {a.batch} | "
          f"{dt:.2f} s/paso | {a.batch * a.ctx / dt:,.0f} tok/s")
    pstats.Stats(perfil).sort_stats("tottime").print_stats(12)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
