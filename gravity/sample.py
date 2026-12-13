"""Talk to a checkpoint:  python -m gravity "Hola, Gravity" """

from __future__ import annotations

import argparse
import sys
import time

from . import model as M
from .io import describe, load, resolve_weights
from .tokenizer import decode, encode


def generate(weights, prompt="", max_tokens=200, temperature=0.8, top_k=40, seed=None,
             stream=True, stats=True):
    params, cfg, meta = load(weights)
    ids = [int(i) for i in encode(prompt)]
    if not ids:
        ids = [int(i) for i in encode("\n")]
    shown = decode(ids)
    if stream:
        sys.stdout.write(shown)
        sys.stdout.flush()
    t0 = time.perf_counter()
    produced = 0
    for nxt in M.sample_stream(params, cfg, ids, max_tokens, temperature, top_k, seed):
        ids.append(nxt)
        produced += 1
        if not stream:
            continue
        # a byte can end mid-character: hold back the incomplete tail
        text = decode(ids).rstrip("\ufffd")
        if text != shown:
            if text.startswith(shown):
                sys.stdout.write(text[len(shown) :])
                shown = text
            else:
                shown = text
            sys.stdout.flush()
    elapsed = time.perf_counter() - t0
    if stream:
        sys.stdout.write("\n")
    if stats:
        rate = produced / elapsed if elapsed > 0 else 0.0
        print(
            f"\n[{describe(cfg)} | {meta.get('name', weights)} | "
            f"{produced} bytes in {elapsed:.1f}s | {rate:.1f} bytes/s]",
            file=sys.stderr,
        )
    return decode(ids)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="gravity", description=__doc__)
    ap.add_argument("prompt", nargs="*", help="text to continue (empty = interactive)")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--max-tokens", dest="max_tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", dest="top_k", type=int, default=40)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--no-stats", dest="stats", action="store_false")
    args = ap.parse_args(argv)

    args.weights = str(resolve_weights(args.weights))
    prompt = " ".join(args.prompt)
    if not prompt and sys.stdin.isatty():
        print(f"gravity — {args.weights} (Ctrl-D para salir)", file=sys.stderr)
        while True:
            try:
                line = input("\n> ")
            except (EOFError, KeyboardInterrupt):
                print()
                return 0
            if not line.strip():
                continue
            generate(
                args.weights,
                line + "\n",
                args.max_tokens,
                args.temperature,
                args.top_k,
                args.seed,
                stats=False,
            )
    if not prompt and not sys.stdin.isatty():
        prompt = sys.stdin.read()
    generate(args.weights, prompt, args.max_tokens, args.temperature, args.top_k, args.seed,
             stats=args.stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
