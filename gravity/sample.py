"""Talk to a checkpoint:  python -m gravity "Hola, Gravity" """

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from . import model as M
from .io import describe, load, resolve_weights
from .tokenizer import decode, encode

USER_MARK = "<usuario>"
BOT_MARK = "<gravity>"
CHAT_PROMPT = f"{USER_MARK} {{message}}\n{BOT_MARK} "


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


def _visible(text: str) -> str:
    """Drop the next turn's marker (and any half-written one) from the output."""
    cut = text.find(USER_MARK)
    if cut >= 0:
        return text[:cut]
    for k in range(len(USER_MARK) - 1, 0, -1):
        if text.endswith(USER_MARK[:k]):
            return text[: -k]
    return text


def chat_reply(weights, message, max_tokens=200, temperature=0.7, top_k=40, seed=None):
    """One turn in the <usuario>/<gravity> format; stops at the next user turn."""
    params, cfg, meta = load(weights)
    prompt = CHAT_PROMPT.format(message=message.strip())
    ids = [int(i) for i in encode(prompt)]
    n_prompt = len(ids)
    sys.stdout.write(prompt)
    sys.stdout.flush()

    t0 = time.perf_counter()
    produced = 0
    printed = 0
    stopped = False
    for nxt in M.sample_stream(params, cfg, ids, max_tokens, temperature, top_k, seed):
        ids.append(nxt)
        produced += 1
        generated = decode(ids[n_prompt:]).rstrip("\ufffd")
        visible = _visible(generated)
        if len(visible) > printed:
            sys.stdout.write(visible[printed:])
            printed = len(visible)
            sys.stdout.flush()
        if USER_MARK in generated:
            stopped = True
            break
    if not stopped:
        print()

    answer = _visible(decode(ids[n_prompt:]).rstrip("\ufffd")).strip()
    elapsed = time.perf_counter() - t0
    print(
        f"[{produced} bytes in {elapsed:.1f}s | {produced/max(elapsed, 1e-9):.0f} bytes/s | "
        f"{meta.get('name', weights)}]",
        file=sys.stderr,
    )
    return answer


def main(argv=None):
    ap = argparse.ArgumentParser(prog="gravity", description=__doc__)
    ap.add_argument("prompt", nargs="*", help="text to continue (empty = interactive)")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--max-tokens", dest="max_tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", dest="top_k", type=int, default=40)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--no-stats", dest="stats", action="store_false")
    ap.add_argument("--chat", action="store_true",
                    help="formato de conversación: <usuario> ... / <gravity> ...")
    args = ap.parse_args(argv)

    explicit = args.weights is not None
    args.weights = str(resolve_weights(args.weights))
    if args.chat and not explicit:
        chat = Path(args.weights).with_name("gravity-chat.npz")
        if chat.exists():
            args.weights = str(chat)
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
            if args.chat:
                chat_reply(args.weights, line, args.max_tokens, 0.7, args.top_k, args.seed)
            else:
                generate(
                    args.weights,
                    line + "\n",
                    args.max_tokens,
                    args.temperature,
                    args.top_k,
                    args.seed,
                    stats=False,
                )
    if args.chat:
        if prompt:
            turns = [prompt]
        elif not sys.stdin.isatty():
            turns = [line for line in sys.stdin.read().splitlines() if line.strip()]
        else:
            turns = []
        if not turns:
            print('uso: gravity --chat "hola"', file=sys.stderr)
            return 2
        for message in turns:
            chat_reply(args.weights, message, args.max_tokens, 0.7, args.top_k, args.seed)
        return 0

    if not prompt and not sys.stdin.isatty():
        prompt = sys.stdin.read()
    generate(args.weights, prompt, args.max_tokens, args.temperature, args.top_k, args.seed,
             stats=args.stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
