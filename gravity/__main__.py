"""One entry point:  python -m gravity [sample|train|eval|learn|bench|info|...] ...

With no subcommand, `python -m gravity "Hola"` generates text.
"""

from __future__ import annotations

import sys

USAGE = """gravity — una IA local muy pequeña

  gravity                               abrir el TUI (hablar, aprender, corregir)
  gravity -t                            la CLI de líneas, sin pantalla completa
  gravity -p                            sin pantalla: solo texto (Raspberry, SSH)
  gravity ui --web                      la ventana, en el navegador
  gravity telegram                      hablarle y recibir avisos por Telegram
  gravity mcp                           servidor MCP por stdio, para Claude y otras IAs
  gravity voice                         hablarle en voz alta, como Alexa (Vosk + Piper)
  gravity "Hola"                        una respuesta y salir
  python -m gravity "Hola"              una respuesta y salir (weights/gravity.npz)
  python -m gravity train --help         entrenar desde cero
  python -m gravity eval --help          medir bits por byte
  python -m gravity learn --help         aprender texto nuevo (con freno de olvido)
  python -m gravity evolve               mejorarse a sí mismo: escribe, se corrige y se examina
  python -m gravity fix "¿…?" --right "…"  aprender de un error concreto
  python -m gravity serve                servirlo a otras IAs por HTTP (y aprender por /learn)
  python -m gravity bench                medir velocidad y memoria
  python -m gravity info                 qué hay en el checkpoint

Backend: GRAVITY_BACKEND=cupy para GPU NVIDIA (Colab), numpy por defecto.
"""

COMMANDS = {"train", "eval", "learn", "evolve", "bench", "info", "sample", "serve",
            "fix", "cli", "ui", "telegram", "mcp", "voice"}


def info(argv):
    import argparse
    import json

    from .io import describe, read_meta, resolve_weights

    ap = argparse.ArgumentParser(prog="gravity info")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    args.weights = str(resolve_weights(args.weights))
    meta = read_meta(args.weights)
    data = {"weights": args.weights, "config": describe(meta.get("cfg") or {}), "meta": meta}

    if args.json:
        print(json.dumps(data, indent=2, ensure_ascii=False))
    else:
        print(f"{args.weights}\n  {data['config']}")

        for k, v in meta.items():
            if k != "cfg":
                print(f"  {k}: {v}")

    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)

    if argv and argv[0] in ("-h", "--help", "help"):
        print(USAGE)
        return 0

    # `-p` is explicit: opens the plain session even with no terminal attached
    # (a Raspberry Pi over SSH, or a service feeding lines through stdin).
    if argv and argv[0] in ("-p", "--plain"):
        from .repl import main as run

        return run(argv) or 0

    # `-t` / `--text`: the line-based terminal session even when a TTY is available.
    if argv and argv[0] in ("-t", "--text"):
        from .repl import main as run

        return run(argv[1:]) or 0

    # Bare `gravity` opens the TUI. So do bare options (`gravity --theme blue`)
    # when a terminal is attached.
    if (
        (not argv or argv[0] in ("--theme", "--mode", "--effort"))
        and sys.stdin.isatty()
        and sys.stdout.isatty()
    ):
        from .tui import main as run

        return run(argv) or 0

    cmd = argv[0] if argv and argv[0] in COMMANDS else "sample"
    rest = argv[1:] if argv and argv[0] in COMMANDS else argv

    if cmd == "cli":
        from .repl import main as run

        return run(rest) or 0

    if cmd == "mcp":
        from .mcp import main as run

        return run(rest)

    if cmd == "voice":
        from .voz import main as run

        return run(rest)

    if cmd == "telegram":
        from .telegram import main as run

        return run(rest)

    if cmd == "ui":
        if {"--web", "--mobile", "--voice"} & set(rest):  # web window options
            from .ui import main as run

            return run([a for a in rest if a != "--web"]) or 0

        from .tui import main as run

        return run(rest) or 0

    if cmd == "train":
        from .train import main as run

        return run(rest) or 0

    if cmd == "eval":
        from .eval import main as run

        return run(rest) or 0

    if cmd == "learn":
        from .learn import main as run

        return run(rest) or 0

    if cmd == "evolve":
        from .evolve import main as run

        return run(rest) or 0

    if cmd == "bench":
        from .bench import main as run

        return run(rest) or 0

    if cmd == "info":
        return info(rest)

    if cmd == "fix":
        from .corregir import main as run

        return run(rest) or 0

    if cmd == "serve":
        from .serve import main as run

        return run(rest) or 0

    from .sample import main as run

    return run(rest) or 0


if __name__ == "__main__":
    raise SystemExit(main())
