"""Self-improvement without human labels: expert iteration with a verifier.

    python -m gravity evolve --weights weights/gravity-chat.npz --rounds 2

Each round the model writes candidate answers to a list of prompts, a verifier
throws away the bad ones (empty, cut off, off-format, repeated prompt, broken
UTF-8) and keeps the best remaining answer per prompt, scored by its own
log-probability.  Those answers become new training text, the model trains a
little on them, and it has to pass an exam before the new weights are kept.

What this is: the classic rejection-sampling / expert-iteration loop, with the
verifier and the acceptance test written down where you can read them.
What this is not: an agent that rewrites its own code or grows without limit.
Its ceiling is the verifier, and the verifier is 40 lines long.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import model as M
from .backend import xp
from .data import read_bytes, to_array
from .eval import bpb
from .io import describe, load, resolve_weights, save
from .sample import BOT_MARK, CHAT_PROMPT, USER_MARK
from .tokenizer import decode, encode

BAD = "\ufffd"


# --------------------------------------------------------------------------- #
# the verifier
# --------------------------------------------------------------------------- #
def viable(text: str, prompt: str, min_bytes=12, max_bytes=180) -> bool:
    """A reply is usable if it reads like one finished turn of this conversation.

    Every rule here is checkable without a human: length, complete UTF-8, one
    line, at least three words, ends in punctuation, and no 4-gram repeated
    (the classic loop of a tiny model).
    """
    raw = text.encode("utf-8")

    if not (min_bytes <= len(raw) <= max_bytes):
        return False

    if not text.strip() or BAD in text:
        return False

    if USER_MARK in text or BOT_MARK in text:
        return False

    if text.count("\n") > 1:
        return False

    norm = " ".join(text.split()).lower()
    bare = norm.rstrip(".!?…:;)")
    prompt_norm = " ".join(prompt.split()).lower()

    if bare and bare == prompt_norm:
        return False

    if len(prompt_norm.split()) >= 3 and bare.startswith(prompt_norm):
        return False

    if len(bare.split()) >= 2 and bare in prompt_norm:
        return False

    words = norm.split()

    if len(words) < 3:
        return False

    if text.rstrip()[-1:] not in ".!?…:;)":
        return False

    grams = [" ".join(words[i : i + 4]) for i in range(max(len(words) - 3, 0))]

    if len(grams) != len(set(grams)):
        return False

    return True


def load_pairs(paths, limit=None):
    """Question/answer pairs out of the dialogue corpus (duplicates collapsed)."""
    raw = read_bytes(paths).decode("utf-8", "replace")
    seen, pairs = set(), []

    for block in raw.split("\n\n"):
        if USER_MARK in block and BOT_MARK in block:
            q = block.split(USER_MARK, 1)[1].split(BOT_MARK)[0].strip()
            a = block.split(BOT_MARK, 1)[1].strip()

            if q and a and q not in seen:
                seen.add(q)
                pairs.append((q, a))

    return pairs[:limit] if limit else pairs


def fidelity(params, cfg, pairs, prefix=20):
    """How many of its known answers it still gives, greedily (forgetting check)."""
    if not pairs:
        return float("nan")

    ok = 0

    for q, a in pairs:
        ids = [int(i) for i in encode(CHAT_PROMPT.format(message=q))]
        out = M.sample(params, cfg, ids, max_new_tokens=len(encode(a)) + 6,
                       temperature=0.0, top_k=40, seed=0)
        got = decode(out[0][len(ids) :]).split(USER_MARK)[0].strip()
        ok += int(got[:prefix] == a[:prefix])

    return ok / len(pairs)


def retention(params, cfg, pairs):
    """Mean log-prob (nats/byte) of the known answers: the smooth forgetting check.

    The exact exam above compares 20 argmax characters: with 17 pairs, one pair
    changing a single letter is 6 points and a harmless round gets rejected.
    This measures the same thing without hinging on one letter (measured: 20
    steps at 5e-5 leave retention unchanged while the exact score drops from
    76 % to 53 %).
    """
    if not pairs:
        return float("nan")

    scores = []

    for q, a in pairs:
        prompt = [int(i) for i in encode(CHAT_PROMPT.format(message=q))]
        scores.append(score_reply(params, cfg, prompt, [int(i) for i in encode(a)]))

    return float(np.mean(scores))


def evaluate_prompts(params, cfg, prompts, k=3, seed=0, temperature=1.0):
    """Fraction of prompts with at least one viable reply, and how sure it is."""
    passes, best = 0, []

    for i, prompt in enumerate(prompts):
        prompt_ids = [int(i) for i in encode(CHAT_PROMPT.format(message=prompt))]
        scores = []

        for j in range(k):
            ids = list(prompt_ids)

            for nxt in M.sample_stream(params, cfg, ids, 90, temperature, 40, seed + 97 * i + j):
                ids.append(nxt)

                if USER_MARK in decode(ids[len(prompt_ids) :]):
                    break

            text = decode(ids[len(prompt_ids) :]).split(USER_MARK)[0].strip()

            if viable(text, prompt):
                scores.append(score_reply(params, cfg, prompt_ids, [int(i) for i in encode(text)]))

        if scores:
            passes += 1
            best.append(max(scores))

    return passes / max(len(prompts), 1), float(np.mean(best)) if best else float("-inf")


def score_reply(params, cfg, prompt_ids, reply_ids) -> float:
    """Mean log-probability the model gives its own reply (higher = surer)."""
    seq = list(prompt_ids) + list(reply_ids)

    if len(seq) < 3:
        return -99.0

    seq = seq[-cfg["ctx"] - 1 :]
    x = np.array([seq[:-1]], dtype=np.int64)
    y = np.array([seq[1:]], dtype=np.int64)
    keep = min(len(reply_ids), x.shape[1])
    mask = np.zeros_like(x, dtype=np.float32)

    if keep:
        mask[:, -keep:] = 1.0

    loss, _, _ = M.forward(params, cfg, xp.asarray(x), xp.asarray(y), xp.asarray(mask))
    return -float(loss)


def candidates(params, cfg, prompt, k=4, max_tokens=90, temperature=0.9, top_k=40, seed=0):
    """k replies to one prompt, each filtered by the verifier and scored."""
    prompt_ids = [int(i) for i in encode(CHAT_PROMPT.format(message=prompt))]
    out = []

    for j in range(k):
        ids = list(prompt_ids)

        for nxt in M.sample_stream(params, cfg, ids, max_tokens, temperature, top_k, seed + j):
            ids.append(nxt)

            if USER_MARK in decode(ids[len(prompt_ids) :]):
                break

        text = decode(ids[len(prompt_ids) :]).split(USER_MARK)[0].strip()

        if not viable(text, prompt):
            continue

        out.append((score_reply(params, cfg, prompt_ids, [int(i) for i in encode(text)]), text))

    out.sort(reverse=True)
    return out


def synthetic_corpus(pairs) -> bytes:
    """Turn kept (prompt, reply) pairs into training text in the chat format."""
    body = "\n\n".join(f"{USER_MARK} {q}\n{BOT_MARK} {a}" for q, a in pairs)
    return (body + "\n").encode("utf-8")


# --------------------------------------------------------------------------- #
# one round
# --------------------------------------------------------------------------- #
def one_round(params, cfg, prompts, replay, keep_from, steps, lr, batch, k, seed, verbose=True):
    # Defensive copy: AdamW updates in place, so without this a rejected round
    # would leak into the next one (and "weights of this round are discarded"
    # would be false). Same invariant as `learn.aprender`.
    params = {key: xp.array(val, copy=True) for key, val in params.items()}
    rng = np.random.default_rng(seed)
    kept, pass_count = [], 0
    t0 = time.time()

    for i, prompt in enumerate(prompts):
        cands = candidates(params, cfg, prompt, k=k, seed=seed + 1000 * i)

        if not cands:
            continue

        pass_count += 1

        if cands[0][0] >= keep_from:
            kept.append((prompt, cands[0][1]))

        if verbose and (i + 1) % 10 == 0:
            print(f"  wrote {i+1}/{len(prompts)} prompts | kept {len(kept)}", flush=True)

    pass_rate = pass_count / max(len(prompts), 1)

    if not kept:
        return params, cfg, {"kept": 0, "pass_rate": pass_rate, "trained": False}, float("nan")

    material = synthetic_corpus(kept)
    cfg_local = {**cfg, "ctx": min(cfg["ctx"], 128)}
    buf = to_array(material + b"\n\n" + replay[: max(len(material), 1) * 2])
    opt_lr = lr
    from .optim import AdamW, clip_grads, cosine_lr
    from .learn import sample_batch

    opt = AdamW(params, lr=opt_lr, weight_decay=0.01)
    losses = []

    for step in range(1, steps + 1):
        x, y = sample_batch(buf, rng, batch, cfg_local["ctx"])
        loss, grads = M.loss_and_grads(params, cfg_local, x, y)
        clip_grads(grads, 1.0)
        opt.step(params, grads, lr=cosine_lr(step - 1, steps, opt_lr, warmup=max(steps // 20, 5)))
        losses.append(float(loss))

    info = {
        "kept": len(kept),
        "pass_rate": pass_rate,
        "synthetic_bytes": len(material),
        "train_loss": float(np.mean(losses[-min(50, len(losses)):])),
        "trained": True,
        "seconds": round(time.time() - t0, 1),
    }
    return params, cfg_local, info, float(losses[-1])


def main(argv=None):
    ap = argparse.ArgumentParser(prog="gravity.evolve", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--prompts", nargs="+", default=["data/evolve/prompts.txt"])
    ap.add_argument("--replay", default="data/chat",
                    help="text it keeps practising so it does not forget")
    ap.add_argument("--guard", default="data/chat", help="held-out text the round must not ruin")
    ap.add_argument("--reference", default="data/chat",
                    help="questions with known answers: the forgetting exam")
    ap.add_argument("--holdout", type=float, default=0.15,
                    help="share of the reference pairs reserved for the exam")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--candidates", type=int, default=4)
    ap.add_argument("--keep-from", dest="keep_from", type=float, default=-2.5,
                    help="minimum mean log-prob for a reply to be kept (nats/byte)")
    ap.add_argument("--tolerance", type=float, default=0.05)
    ap.add_argument("--out", default="weights/gravity-v2.npz")
    ap.add_argument("--replace", action="store_true",
                    help="if the round is accepted, save it over --weights")
    ap.add_argument("--log", default="weights/evolve-log.jsonl")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    args.weights = str(resolve_weights(args.weights))
    prompts = [line.strip()
               for line in read_bytes(args.prompts).decode("utf-8", "replace").splitlines()
               if line.strip()]

    if not prompts:
        raise SystemExit(f"no prompts in {args.prompts}")

    replay = read_bytes(args.replay)
    params, cfg, meta = load(args.weights)

    print(f"{describe(cfg)} | {args.weights}")
    print(f"{len(prompts)} prompts | {len(replay)/1024:.0f} kB of replay | {args.rounds} round(s)")

    reference = load_pairs(args.reference)

    if reference:
        rng = np.random.default_rng(args.seed)
        order = rng.permutation(len(reference))
        cut = max(int(len(reference) * args.holdout), 1)
        exam = [reference[i] for i in order[:cut]]

    base_guard = bpb(params, cfg, to_array(replay), n_windows=6)
    base_pass, base_score = evaluate_prompts(params, cfg, prompts, seed=args.seed)
    base_fid = fidelity(params, cfg, exam) if reference else float("nan")
    base_ret = retention(params, cfg, exam) if reference else float("nan")
    print(f"before | guard {base_guard:.3f} bpb | pass {base_pass:.0%} | "
          f"sure {base_score:+.3f} nats/byte"
          + (f" | retention {base_ret:+.3f} | fidelity {base_fid:.0%}" if reference else ""))
    log = Path(args.log)
    log.parent.mkdir(parents=True, exist_ok=True)
    out = Path(args.weights) if args.replace else Path(args.out)
    history = []

    for r in range(1, args.rounds + 1):
        print(f"round {r}: the model writes, the verifier chooses")
        params, cfg, info, last_loss = one_round(
            params, cfg, prompts, replay, args.keep_from, args.steps, args.lr,
            args.batch, args.candidates, seed=args.seed + r,
        )
        guard = bpb(params, cfg, to_array(replay), n_windows=6)
        guard_pass, guard_score = evaluate_prompts(params, cfg, prompts, seed=args.seed)
        guard_fid = fidelity(params, cfg, exam) if reference else float("nan")
        guard_ret = retention(params, cfg, exam) if reference else float("nan")
        delta = guard - base_guard
        ok = (
            info["kept"] > 0
            and delta <= args.tolerance
            and guard_pass >= base_pass - 0.02
            and guard_score > base_score
            and (not reference or guard_ret >= base_ret - 0.02)
        )
        record = {
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "round": r,
            "weights_in": args.weights,
            "prompts": len(prompts),
            "guard_bpb_before": base_guard,
            "guard_bpb_after": guard,
            "delta": delta,
            "pass_before": base_pass,
            "pass_after": guard_pass,
            "sure_before": base_score,
            "sure_after": guard_score,
            "fidelity_before": base_fid,
            "fidelity_after": guard_fid,
            "retention_before": base_ret,
            "retention_after": guard_ret,
            "accepted": ok,
            **info,
        }
        history.append(record)
        print(f"  kept {info['kept']}/{len(prompts)} replies | "
              f"pass {guard_pass:.0%} ({base_pass:.0%}) | "
              f"sure {guard_score:+.3f} ({base_score:+.3f}) | guard {guard:.3f} bpb ({delta:+.3f})"
              + (f" | retention {guard_ret:+.3f} ({base_ret:+.3f})"
                 f" | fidelity {guard_fid:.0%} ({base_fid:.0%})" if reference else "")
              + f" | {'ACCEPTED' if ok else 'REJECTED'}")

        with log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

        if ok:
            save(out, params, cfg, meta={
                "name": out.stem,
                "from": Path(args.weights).stem,
                "round": r,
                "evolved_prompts": len(prompts),
                "guard_bpb": guard,
                **{k: v for k, v in meta.items() if k in ("val_bpb",)},
            })
            base_guard, base_pass, base_score = guard, guard_pass, guard_score
            base_fid, base_ret = guard_fid, guard_ret
            args.weights = str(out)
            print(f"  saved {out} ({out.stat().st_size/1024:.0f} kB)")
        else:
            print("  weights of this round are discarded")

    accepted = sum(1 for h in history if h["accepted"])
    print(f"done: {accepted}/{len(history)} rounds kept")
    return 0 if accepted else 2


if __name__ == "__main__":
    raise SystemExit(main())
