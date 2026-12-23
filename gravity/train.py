"""Pre-training: python -m gravity.train --data data/seed --steps 3000"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import model as M
from .backend import describe_backend, xp
from .data import Corpus, read_bytes
from .io import make_defaults, save
from .optim import AdamW, clip_grads, cosine_lr


def bits_per_byte(loss: float) -> float:
    return float(loss) / float(np.log(2.0))


def evaluate(params, cfg, corpus, batch=8, iters=6):
    """Mean loss per target byte over a fixed slice of the validation tail."""
    losses, kept = [], []

    for i in range(iters):
        x, y = corpus.val_batch(batch, cfg["ctx"], offset_tokens=i * corpus_span(cfg))
        loss, _, _ = M.forward(params, cfg, xp.asarray(x), xp.asarray(y))
        losses.append(float(loss))
        kept.append(int((y >= 0).sum()))

    return float(np.average(losses, weights=kept)) if sum(kept) else float(np.mean(losses))


def corpus_span(cfg, batch=8):
    return cfg["ctx"] * batch


def build_cfg(args) -> dict:
    cfg = make_defaults(M.DEFAULTS)
    cfg.update(
        ctx=args.ctx,
        d_model=args.d_model,
        d_ff=args.d_ff,
        n_layer=args.n_layer,
        n_head=args.n_head,
    )

    if getattr(args, "nope", False):
        cfg["nope"] = 1

    if args.moe_experts:
        cfg.update(
            moe=1,
            n_experts=args.moe_experts,
            moe_topk=args.moe_topk,
            d_latent=args.d_latent,
            d_ff_expert=args.d_ff_expert,
            d_ff_shared=args.d_ff_shared,
        )

    if args.arch == "k3":
        # K3 always routes: the latent MoE is half of the block.
        cabezas = args.kda_heads or (4 if cfg["d_model"] % 4 == 0 and cfg["d_model"] >= 32 else 2)
        dim = args.kda_dim or cfg["d_model"] // cabezas
        cfg.update(
            arch="k3",
            kda_heads=cabezas,
            kda_dim=dim,
            moe=1,
            n_experts=args.moe_experts or 8,
            moe_topk=args.moe_topk,
            d_latent=args.d_latent,
            d_ff_expert=args.d_ff_expert,
            d_ff_shared=args.d_ff_shared,
        )

        if args.hyper:
            cfg["hyper"] = args.hyper
            cfg["hc_iters"] = 6

        if cfg["kda_heads"] * cfg["kda_dim"] != cfg["d_model"]:
            raise SystemExit("--kda-heads * --kda-dim must equal --d-model")

    gamma = 0.01 if args.moe_balance is None else args.moe_balance

    if gamma and cfg.get("moe"):
        cfg["moe_balance"] = gamma

    if cfg["d_model"] % cfg["n_head"]:
        raise SystemExit("--d-model must be divisible by --n-head")

    return cfg


def train(args):
    rng = np.random.default_rng(args.seed)
    raw = read_bytes(args.data)

    if not raw:
        raise SystemExit(f"no .txt/.md files under {args.data}")

    corpus = Corpus(raw, val_bytes=args.val_bytes, sft=args.sft)
    cfg = build_cfg(args)
    tokens_budget = args.steps * args.batch * cfg["ctx"]

    if args.resume:
        from .io import load

        params, cfg, _ = load(args.resume)
        print(f"resumed {args.resume}: {M.n_params(cfg):,} params")

        if args.moe_balance and cfg.get("moe") and not cfg.get("moe_balance"):
            # A checkpoint from before balancing: the bias starts at zero, so it
            # initially routes exactly the same, and spreads the load from there.
            cfg["moe_balance"] = args.moe_balance

            for i in range(cfg["n_layer"]):
                params.setdefault(f"l{i}.route_bias", xp.zeros(cfg["n_experts"], dtype=xp.float32))

            print(f"equilibrado DeepSeek V3 añadido al reanudar (γ={args.moe_balance:g})")
    else:
        params = M.init_params(cfg, seed=args.seed)

    opt = AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    out = Path(args.out)
    log_path = out.with_suffix(".log.jsonl")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = log_path.open("a", encoding="utf-8")

    print(
        f"gravity: {M.n_params(cfg):,} params | {len(corpus.train):,} train bytes | "
        f"{len(corpus.val):,} val bytes | {tokens_budget/1e6:.1f}M tokens | ctx {cfg['ctx']} | "
        f"{describe_backend()}"
    )
    best = float("inf")
    t0 = time.time()
    deadline = t0 + args.minutes * 60 if args.minutes else None
    seen = 0
    running = []
    step = 0

    for step in range(1, args.steps + 1):
        lr = cosine_lr(step - 1, args.steps, args.lr, warmup=args.warmup)
        x, y = corpus.batch(rng, args.batch, cfg["ctx"])
        loss, grads = M.loss_and_grads(params, cfg, xp.asarray(x), xp.asarray(y))
        gnorm = clip_grads(grads, args.clip)
        opt.step(params, grads, lr=lr)
        running.append(float(loss))
        seen += x.size

        if step % args.log_every == 0:
            avg = float(np.mean(running[-args.log_every :]))
            rate = seen / max(time.time() - t0, 1e-9)
            print(
                f"step {step:5d}/{args.steps} | loss {avg:6.3f} | lr {lr:.2e} | "
                f"{rate/1000:6.1f}k tok/s | grad {gnorm:5.2f} | {time.time()-t0:6.0f}s",
                flush=True,
            )
            log.write(json.dumps({"step": step, "loss": avg, "lr": lr, "grad_norm": gnorm}) + "\n")
            log.flush()

        if step % args.eval_every == 0 or step == args.steps:
            val = (evaluate(params, cfg, corpus) if len(corpus.val) > cfg["ctx"] + 2
                   else float("nan"))
            print(f"  val loss {val:.3f} | {bits_per_byte(val):.3f} bits/byte", flush=True)
            log.write(json.dumps({"step": step, "val_loss": val, "val_bpb": bits_per_byte(val)})
                      + "\n")
            log.flush()

            if val < best:
                best = val
                save(
                    out,
                    params,
                    cfg,
                    meta={
                        "name": args.name,
                        "val_loss": val,
                        "val_bpb": bits_per_byte(val),
                        "steps": step,
                        "tokens_seen": int(seen),
                        "corpus_bytes": len(raw),
                        "lr": args.lr,
                    },
                )

        if deadline and time.time() > deadline:
            print(f"time budget reached at step {step}", flush=True)
            break

    val = evaluate(params, cfg, corpus) if len(corpus.val) > cfg["ctx"] + 2 else float("nan")

    if val < best:
        best = val

    save(
        out,
        params,
        cfg,
        meta={
            "name": args.name,
            "val_loss": best,
            "val_bpb": bits_per_byte(best),
            "steps": step,
            "tokens_seen": int(seen),
            "corpus_bytes": len(raw),
            "lr": args.lr,
        },
    )
    log.close()
    print(f"saved {out} ({out.stat().st_size/1024:.0f} kB) | best val {best:.3f} | "
          f"{bits_per_byte(best):.3f} bits/byte | {(time.time()-t0)/60:.1f} min")
    return out


def parser(prog="gravity.train", doc=__doc__):
    ap = argparse.ArgumentParser(prog=prog, description=doc)
    ap.add_argument("--data", nargs="+", default=["data/seed"], help="files or folders of .txt/.md")
    ap.add_argument("--out", default="weights/gravity.npz")
    ap.add_argument("--name", default="gravity")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--ctx", type=int, default=128)
    ap.add_argument("--d-model", dest="d_model", type=int, default=128)
    ap.add_argument("--d-ff", dest="d_ff", type=int, default=512)
    ap.add_argument("--n-layer", dest="n_layer", type=int, default=3)
    ap.add_argument("--n-head", dest="n_head", type=int, default=4)
    ap.add_argument("--lr", type=float, default=6e-3)
    ap.add_argument("--warmup", type=int, default=60)
    ap.add_argument("--weight-decay", dest="weight_decay", type=float, default=0.01)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--val-bytes", dest="val_bytes", type=int, default=65536)
    ap.add_argument("--log-every", dest="log_every", type=int, default=50)
    ap.add_argument("--eval-every", dest="eval_every", type=int, default=250)
    ap.add_argument("--minutes", type=float, default=0, help="stop after this many minutes")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sft", action="store_true",
                    help="chat fine-tuning: no loss on the user's turn, only on Gravity's replies "
                         "(text without <usuario>/<gravity> markers still trains as usual)")
    moe = ap.add_argument_group("mixture of experts (Kimi-K3 style, off by default)")
    moe.add_argument("--moe-experts", dest="moe_experts", type=int, default=0)
    moe.add_argument("--moe-topk", dest="moe_topk", type=int, default=2)
    moe.add_argument("--d-latent", dest="d_latent", type=int, default=48)
    moe.add_argument("--d-ff-expert", dest="d_ff_expert", type=int, default=96)
    moe.add_argument("--d-ff-shared", dest="d_ff_shared", type=int, default=256)
    moe.add_argument("--moe-balance", dest="moe_balance", type=float, default=None,
                     help="γ for DeepSeek V3 auxiliary-loss-free balancing (0 = off). "
                          "From scratch it defaults to 0.01; with --resume it is only added if "
                          "requested, because it costs quality on an already trained model "
                          "(see README)")
    ap.add_argument("--arch", choices=["k3", "gpt"], default="k3",
                    help="k3 (default) = the Gravity block: KDA + latent MoE + SiTU-GLU; "
                         "gpt = the old dense block, kept for compatibility")
    kda = ap.add_argument_group("KDA attention (heads/dim are derived from d_model if not given)")
    kda.add_argument("--kda-heads", dest="kda_heads", type=int, default=0)
    kda.add_argument("--kda-dim", dest="kda_dim", type=int, default=0)
    ap.add_argument("--hyper", type=int, default=0,
                    help="mHC residual streams (DeepSeek V4): 0 = one, 4 = as in V4")
    ap.add_argument("--nope", action="store_true",
                    help="no learned positions: KDA provides order and context costs no parameters")
    return ap


def main(argv=None):
    train(parser().parse_args(argv))


if __name__ == "__main__":
    main()
