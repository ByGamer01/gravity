"""Continual learning with a guard rail.

    python -m gravity.learn --data mis-notas/ --steps 200

The model reads new text, trains a little on it mixed with a replay buffer
(so it does not forget how to speak), and then has to pass two tests:

  1. it must know the new material better than before
  2. it must not get worse on the replay buffer by more than --tolerance

If it fails, the old weights stay.  That is the whole "self-improvement"
story: it learns, and it is allowed to be rejected.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import model as M
from .backend import describe_backend, xp
from .data import to_array
from .eval import bpb
from .io import describe, load, resolve_weights, save
from .optim import AdamW, clip_grads, cosine_lr


def split_material(raw: bytes, holdout: float = 0.15, min_holdout: int = 512):
    """Last `holdout` of the text is the exam; the rest is what it trains on."""
    hold = max(int(len(raw) * holdout), min(min_holdout, len(raw) // 4))

    if len(raw) - hold < 1024:
        raise SystemExit("materials too small: need at least ~2 kB of text")

    return raw[:-hold], raw[-hold:]


def mix(material: bytes, replay: bytes, ratio: float, seed: int = 0) -> bytes:
    """`ratio` of the training buffer is new material, the rest is replay.

    The replay slice starts at a random offset so nothing memorises the head of
    the old corpus (which is also what the evaluation measures).
    """
    if not replay or ratio >= 1.0:
        return material

    need = int(len(material) * (1.0 - ratio) / max(ratio, 1e-6))

    if need <= len(replay):
        hi = max(len(replay) - need, 0)
        start = int(np.random.default_rng(seed).integers(0, hi + 1)) if hi else 0
        return material + b"\n\n" + replay[start : start + need]

    reps = need // max(len(replay), 1) + 1
    return material + b"\n\n" + (replay * reps)[:need]


def sample_batch(buf, rng, batch, ctx):
    hi = len(buf) - ctx - 1
    starts = rng.integers(0, hi, size=batch)
    x = np.stack([buf[i : i + ctx] for i in starts])
    y = np.stack([buf[i + 1 : i + 1 + ctx] for i in starts])
    return xp.asarray(x), xp.asarray(y)


def ultima_capa(params, cfg) -> set:
    """Last-layer weights: correcting only there changes the answer and forgets less."""
    return {k for k in params if k.startswith(f"l{cfg['n_layer'] - 1}.")}


def learn(params, cfg, material: bytes, replay: bytes, steps=200, lr=1e-4, batch=8,
          ratio=0.2, rng=None, log_every=50, ctx_limit=None, entrenables=None):
    rng = rng or np.random.default_rng(0)
    ctx = min(cfg["ctx"], ctx_limit or cfg["ctx"])
    cfg = {**cfg, "ctx": ctx}
    buf = to_array(mix(material, replay, ratio, seed=int(rng.integers(0, 10**6))))
    opt = AdamW(params, lr=lr, weight_decay=0.01)
    losses = []

    for step in range(1, steps + 1):
        x, y = sample_batch(buf, rng, batch, ctx)
        loss, grads = M.loss_and_grads(params, cfg, x, y)

        if entrenables is not None:
            grads = {k: g if k in entrenables else g * 0 for k, g in grads.items()}

        clip_grads(grads, 1.0)
        # Only trainable weights go through AdamW: frozen ones are untouched, weight decay included.
        vivos = params if entrenables is None else {k: params[k] for k in entrenables}
        opt.step(vivos, grads, lr=cosine_lr(step - 1, steps, lr, warmup=max(steps // 20, 5)))
        del grads  # freed before the next forward, not after it: one gradient set at a time
        losses.append(float(loss))

        if log_every and step % log_every == 0:
            print(f"  learn step {step}/{steps} | loss {np.mean(losses[-log_every:]):.3f}",
                  flush=True)

    return params, cfg, float(np.mean(losses[-min(50, len(losses)):]))


def aprender(params, cfg, raw: bytes, replay: bytes, steps=200, lr=1e-4, batch=8,
             ratio=0.2, tolerance=0.05, seed=0, entrenables=None):
    """Train on `raw` mixed with `replay` and return (params, verdict).

    Shared by the CLI and the HTTP service: splits the material into training
    and exam, trains, and only approves if the model knows the new material
    better without getting worse on the old one by more than `tolerance`.
    """
    # Defensive copy: AdamW updates in place, so without this a rejected attempt
    # would leave the weights (and the service) modified even if never saved.
    params = {k: xp.array(v, copy=True) for k, v in params.items()}
    material_train, material_holdout = split_material(raw)
    antes_nuevo = bpb(params, cfg, to_array(material_holdout), n_windows=4)
    antes_viejo = bpb(params, cfg, to_array(replay), n_windows=4) if replay else float("nan")
    params, cfg, train_loss = learn(
        params, cfg, material_train, replay, steps=steps, lr=lr, batch=batch,
        ratio=ratio, rng=np.random.default_rng(seed), entrenables=entrenables,
    )
    despues_nuevo = bpb(params, cfg, to_array(material_holdout), n_windows=4)
    despues_viejo = bpb(params, cfg, to_array(replay), n_windows=4) if replay else float("nan")
    delta_nuevo = despues_nuevo - antes_nuevo
    delta_viejo = despues_viejo - antes_viejo if replay else 0.0
    aceptado = bool(despues_nuevo < antes_nuevo and (not replay or delta_viejo <= tolerance))
    veredicto = {
        "before": {"new_bpb": antes_nuevo, "replay_bpb": antes_viejo},
        "after": {"new_bpb": despues_nuevo, "replay_bpb": despues_viejo},
        "delta_new": delta_nuevo,
        "delta_replay": delta_viejo,
        "train_loss": train_loss,
        "accepted": aceptado,
        "tolerance": tolerance,
        "material_bytes": len(raw),
    }
    return params, cfg, veredicto


def main(argv=None):
    ap = argparse.ArgumentParser(prog="gravity.learn", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--data", nargs="+", required=True, help="new text to learn from")
    ap.add_argument("--corrections", dest="correcciones", default="data/chat/correcciones.txt",
                    help="mistakes fixed with `gravity fix`: learned as new material")
    ap.add_argument("--replay", default="data/seed", help="old text kept in the mix")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=8)
    # Measured with 4 kB of material: 0.5 leaves replay at +0.086 bpb (rejected),
    # 0.25 at +0.050 (barely accepted) and 0.2 at +0.039 (accepted with margin).
    ap.add_argument("--ratio", type=float, default=0.2,
                    help="share of new material in the buffer")
    ap.add_argument("--tolerance", type=float, default=0.05,
                    help="max bits/byte the replay set may get worse before rejecting")
    ap.add_argument("--out", default=None)
    ap.add_argument("--replace", action="store_true", help="overwrite --weights if accepted")
    ap.add_argument("--log", default="weights/learn-log.jsonl")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    from .data import read_bytes

    args.weights = str(resolve_weights(args.weights))
    raw = read_bytes(args.data)

    if not raw:
        raise SystemExit(f"no .txt/.md files under {args.data}")

    # User corrections are new material too: otherwise they would be stored in
    # the log and never learned.
    corregido = Path(args.correcciones)

    if corregido.is_file():
        texto = corregido.read_bytes()

        if texto.strip():
            raw = raw + b"\n\n" + texto
            print(f"correcciones: {len(texto)/1024:.1f} kB de {corregido}")

    replay = read_bytes(args.replay) if args.replay else b""
    params, cfg, meta = load(args.weights)

    print(f"base: {describe(cfg)} | {args.weights} | {len(raw)/1024:.1f} kB of new material")

    t0 = time.time()
    params, cfg, verdict = aprender(
        params, cfg, raw, replay,
        steps=args.steps, lr=args.lr, batch=args.batch, ratio=args.ratio,
        tolerance=args.tolerance, seed=args.seed,
    )
    before_new = verdict["before"]["new_bpb"]
    before_old = verdict["before"]["replay_bpb"]
    after_new = verdict["after"]["new_bpb"]
    after_old = verdict["after"]["replay_bpb"]
    delta_new = verdict["delta_new"]
    delta_old = verdict["delta_replay"]
    train_loss = verdict["train_loss"]
    accepted = verdict["accepted"]
    print(f"before | new {before_new:.3f} bpb | replay {before_old:.3f} bpb")

    out = Path(args.out or (args.weights if args.replace
                            else args.weights.replace(".npz", "-learned.npz")))
    print(f"after  | new {after_new:.3f} bpb ({delta_new:+.3f}) | "
          f"replay {after_old:.3f} bpb ({delta_old:+.3f})")
    print(f"verdict: {'ACCEPTED' if accepted else 'REJECTED'} "
          f"(needs new<before and replay delta <= {args.tolerance:+.3f})")

    record = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "weights_in": str(args.weights),
        "data": [str(d) for d in args.data],
        "steps": args.steps,
        "lr": args.lr,
        "ratio": args.ratio,
        "material_bytes": len(raw),
        "before": {"new_bpb": before_new, "replay_bpb": before_old},
        "after": {"new_bpb": after_new, "replay_bpb": after_old},
        "train_loss": train_loss,
        "accepted": accepted,
        "weights_out": str(out) if accepted else None,
        "seconds": round(time.time() - t0, 1),
    }

    if accepted:
        save(out, params, cfg, meta={**{k: v for k, v in meta.items() if k != "cfg"},
                                     "learned_from": [Path(d).name for d in args.data],
                                     "learn_steps": args.steps})
        print(f"saved {out} ({out.stat().st_size/1024:.0f} kB)")

    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    return 0 if accepted else 2


if __name__ == "__main__":
    raise SystemExit(main())
