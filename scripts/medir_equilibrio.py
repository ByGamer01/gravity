"""¿Reparte mejor el MoE latente con el equilibrado de DeepSeek V3?

Entrena dos Gravity pequeños iguales (misma semilla, mismos lotes, mismo
corpus) que solo se diferencian en `moe_balance` (γ), y mide sobre el final
del Quijote, que no han visto:

  * desequilibrio = carga del experto más usado / carga media (1.0 = perfecto),
    por capa, promediado en varios lotes;
  * expertos muertos = los que no reciben ni un token;
  * bits/byte de validación, para ver que repartir no cuesta calidad.

    python scripts/medir_equilibrio.py
    python scripts/medir_equilibrio.py --pasos 1500 --gamma 0.001 0.01
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gravity import k3, model as M  # noqa: E402
from gravity.data import to_array  # noqa: E402
from gravity.eval import bpb  # noqa: E402
from gravity.learn import sample_batch  # noqa: E402
from gravity.optim import AdamW, clip_grads, cosine_lr  # noqa: E402

CFG = dict(vocab=256, ctx=64, d_model=64, d_ff=256, n_layer=2, n_head=4, arch="k3",
           kda_heads=2, kda_dim=32, moe=1, n_experts=8, moe_topk=2, d_latent=32,
           d_ff_expert=48, d_ff_shared=128)


def medir(params, cfg, val, lotes=8, seed=123):
    rng = np.random.default_rng(seed)
    deseq, cargas = [], np.zeros((cfg["n_layer"], cfg["n_experts"]))
    for _ in range(lotes):
        x, _ = sample_batch(val, rng, 16, cfg["ctx"])
        _, _, cache = M.forward(params, cfg, x)
        for i, capa in enumerate(cache["layers"]):
            deseq.append(k3.desequilibrio(capa["moe"]))
            cargas[i] += capa["moe"]["carga"]
    muertos = int((cargas == 0).sum())
    return float(np.mean(deseq)), float(np.max(deseq)), muertos


def entrenar(gamma, train, val, pasos, lr, seed):
    cfg = dict(CFG)
    if gamma:
        cfg["moe_balance"] = gamma
    params = M.init_params(cfg, seed)
    opt = AdamW(params, lr=lr, weight_decay=0.01)
    rng = np.random.default_rng(seed)
    t0 = time.time()
    for paso in range(pasos):
        x, y = sample_batch(train, rng, 16, cfg["ctx"])
        _, grads = M.loss_and_grads(params, cfg, x, y)
        clip_grads(grads, 1.0)
        opt.step(params, grads, lr=cosine_lr(paso, pasos, lr))
    medio, peor, muertos = medir(params, cfg, val)
    return dict(gamma=gamma, deseq=medio, peor=peor, muertos=muertos,
                bpb=bpb(params, cfg, val), segundos=time.time() - t0)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pasos", type=int, default=600)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gamma", type=float, nargs="+", default=[0.0, 0.01])
    args = ap.parse_args(argv)

    raw = (Path(__file__).resolve().parent.parent / "data/seed/quijote.txt").read_bytes()
    corte = int(len(raw) * 0.9)
    train, val = to_array(raw[:corte]), to_array(raw[corte:])

    print(f"{'γ':>7} | {'desequilibrio medio':>19} | {'peor capa':>9} | {'muertos':>7} | {'bpb':>6} | s")
    for gamma in args.gamma:
        r = entrenar(gamma, train, val, args.pasos, args.lr, args.seed)
        print(f"{r['gamma']:>7g} | {r['deseq']:>19.2f} | {r['peor']:>9.2f} | {r['muertos']:>7} | "
              f"{r['bpb']:>6.3f} | {r['segundos']:.0f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
