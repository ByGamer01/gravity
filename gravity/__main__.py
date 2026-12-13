"""One entry point:  python -m gravity [sample|train|eval|learn|bench|info] ...

With no subcommand, `python -m gravity "Hola"` generates text.
"""

from __future__ import annotations

import sys

USAGE = """gravity — una IA local muy pequeña

  gravity                               abrir la ventana (interfaz gráfica)
  gravity -p                            sin pantalla: solo texto (Raspberry, SSH)
  gravity cli                           la sesión de terminal, con colores y comandos
  gravity "Hola"                        una respuesta y salir
  python -m gravity "Hola"              una respuesta y salir (weights/gravity.npz)
  python -m gravity train --help         entrenar desde cero
  python -m gravity eval --help          medir bits por byte
  python -m gravity learn --help         aprender texto nuevo (con freno de olvido)
  python -m gravity evolve               mejorarse a sí mismo: escribe, se corrige y se examina
  python -m gravity corregir "¿…?" --bien "…"   aprender de un error concreto
  python -m gravity serve                servirlo a otras IAs por HTTP (y aprender por /learn)
  python -m gravity bench                medir velocidad y memoria
  python -m gravity info                 qué hay en el checkpoint

Backend: GRAVITY_BACKEND=cupy para GPU NVIDIA (Colab), numpy por defecto.
"""

COMMANDS = {"train", "eval", "learn", "evolve", "bench", "info", "sample", "serve",
            "corregir", "cli", "ui"}


def info(argv):
    import argparse
    import json

    from .io import describe, load, resolve_weights

    ap = argparse.ArgumentParser(prog="gravity info")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    args.weights = str(resolve_weights(args.weights))
    params, cfg, meta = load(args.weights)
    data = {"weights": args.weights, "config": describe(cfg), "meta": meta}
    if args.json:
        print(json.dumps(data, indent=2, ensure_ascii=False))
    else:
        print(f"{args.weights}\n  {describe(cfg)}")
        for k, v in meta.items():
            if k != "cfg":
                print(f"  {k}: {v}")
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ("-h", "--help", "help"):
        print(USAGE)
        return 0
    # `-p` es explícito: abre la sesión sin pantalla aunque no haya terminal
    # delante (Raspberry por SSH o un servicio que le pasa líneas por stdin).
    if argv and argv[0] in ("-p", "--plano"):
        from .repl import main as run

        return run(argv) or 0
    # `-t` / `--texto`: la sesión de terminal aunque haya pantalla.
    if argv and argv[0] in ("-t", "--texto"):
        from .repl import main as run

        return run(argv[1:]) or 0
    # `gravity` a secas: si hay pantalla, la ventana; si no, texto pelado.
    if not argv and sys.stdin.isatty() and sys.stdout.isatty():
        from .ui import hay_pantalla, main as run_ui
        from .repl import main as run_repl

        if hay_pantalla():
            return run_ui([]) or 0
        return run_repl(["-p"]) or 0
    cmd = argv[0] if argv and argv[0] in COMMANDS else "sample"
    rest = argv[1:] if argv and argv[0] in COMMANDS else argv
    if cmd == "cli":
        from .repl import main as run

        return run(rest) or 0
    if cmd == "ui":
        from .ui import main as run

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
    if cmd == "corregir":
        from .corregir import main as run

        return run(rest) or 0
    if cmd == "serve":
        from .serve import main as run

        return run(rest) or 0
    from .sample import main as run

    return run(rest) or 0


if __name__ == "__main__":
    raise SystemExit(main())
