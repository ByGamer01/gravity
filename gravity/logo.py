"""Startup logo: a moon in space, drawn with colored blocks.

Shown when `gravity` opens: the moon drawn with characters (two blocks per
pixel so it looks square), the model's actual stats beside it, and the startup
mode notice below. Without a terminal or with `-p` nothing is drawn: text only.
"""

from __future__ import annotations

import getpass
import socket
from pathlib import Path

from . import __version__
from .backend import describe_backend

# . = star, + = faint star, # = moon, % = moon shadow. PALETA: 223 cream (the lit side),
# 180 warm shadow, 186 star, 101 distant star.
SPRITE = [
    ".  +        ",
    "   ###%   . ",
    "  #####% +  ",
    " ######%    ",
    "######%  .  ",
    " #####%     ",
    "  #####%  + ",
    "   ###%  .  ",
    ".           ",
]
PALETA = {
    "#": "223",
    "%": "180",
    ".": "186",
    "+": "101",
}
PLANO = {"#": "██", "%": "▓▓", ".": "··", "+": "··"}
BLOQUE = "██"


def _color(codigo: str, texto: str, activo: bool) -> str:
    return f"\x1b[38;5;{codigo}m{texto}\x1b[0m" if activo else texto


def _fila(fila: str, activo: bool) -> str:
    """One sprite row: two characters per pixel, with or without color."""
    if not activo:
        return "".join(PLANO.get(ch, "  ") for ch in fila)

    trozos: list[str] = []
    actual = None

    for ch in fila:
        codigo = PALETA.get(ch)

        if codigo != actual:
            trozos.append("\x1b[0m")

            if codigo:
                trozos.append(f"\x1b[38;5;{codigo}m")

            actual = codigo

        trozos.append(BLOQUE if codigo else "  ")

    trozos.append("\x1b[0m")
    return "".join(trozos)


def resumen_modelo(cfg: dict, meta: dict | None = None) -> str:
    """One short line: size, depth and block type, without the full describe() dump."""
    meta = meta or {}
    params = meta.get("params")

    if not params:
        from .model import n_params

        params = n_params(cfg)

    bloque = "KDA + LatentMoE" if cfg.get("moe") else "KDA"

    if cfg.get("hyper"):
        bloque += f" + mHC x{cfg['hyper']}"

    from .idioma import t

    miles = f"{int(params):,}".replace(",", t(".", ","))
    return (
        f"{miles} {t('parámetros', 'parameters')} · {cfg['n_layer']} {t('capas', 'layers')} · "
        f"ctx {cfg['ctx']} · {bloque}"
    )


def datos_del_modelo(weights: str, cfg: dict, meta: dict | None = None) -> list[str]:
    """Three factual lines: user, model and weights."""
    ruta = Path(weights)
    kb = ruta.stat().st_size / 1024 if ruta.exists() else 0
    meta = meta or {}
    usuario = f"{getpass.getuser()}@{socket.gethostname().split('.')[0]}"
    pesos = f"{ruta.name} · {kb:.0f} kB · {describe_backend()}"

    if meta.get("val_bpb"):
        pesos += f" · {meta['val_bpb']:.3f} bpb"

    return [usuario, resumen_modelo(cfg, meta), pesos]


def banner(weights: str, cfg: dict, meta: dict | None = None, modo: str = "auto",
           resumen: str = "", color: bool = True) -> str:
    """Full banner: moon on the left, stats on the right, notice below."""
    cabecera = f"Gravity CLI {__version__}"

    if color:
        cabecera = f"\x1b[1m\x1b[38;5;111m{cabecera}\x1b[0m"

    derecha = [cabecera, *datos_del_modelo(weights, cfg, meta)]
    salida = []

    for i, fila in enumerate(SPRITE):
        izquierda = _fila(fila, color)
        texto = derecha[i] if i < len(derecha) else ""
        salida.append(f"{izquierda}  {texto}".rstrip())

    hueco = " " * (len(SPRITE[0]) * 2 + 2)

    for texto in derecha[len(SPRITE):]:
        salida.append(hueco + texto)

    barra = _color("111", "│", color)
    salida.append("")
    from .idioma import t

    for texto in (
        t(f"Modo {modo}: {resumen}", f"{modo} mode: {resumen}"),
        t("Cambia con /mode, o arranca con --mode plan",
          "Change it with /mode, or start with --mode plan"),
        t("Ctrl+C vacía la línea; dos veces seguidas sale · Ctrl+D también",
          "Ctrl+C clears the line; twice in a row exits · Ctrl+D too"),
    ):
        salida.append(f"{barra} {texto}")

    return "\n".join(salida)
