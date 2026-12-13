"""El logo de arranque: una luna en mitad del espacio, en bloques de color.

Es lo que se ve al abrir `gravity`: la luna dibujada con caracteres (dos bloques
por píxel para que quede cuadrada), a su lado los datos de verdad del modelo, y
debajo el aviso de en qué modo arranca. Sin terminal o con `-p` no se pinta
nada: solo el texto.
"""

from __future__ import annotations

import getpass
import socket
from pathlib import Path

from . import __version__
from .backend import describe_backend

# . = estrella, + = estrella tenue, # = luna, % = sombra de la luna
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
    "#": "223",   # crema, la parte iluminada
    "%": "180",   # sombra cálida
    ".": "186",   # estrella
    "+": "101",   # estrella lejana
}
PLANO = {"#": "██", "%": "▓▓", ".": "··", "+": "··"}

BLOQUE = "██"


def _color(codigo: str, texto: str, activo: bool) -> str:
    return f"\x1b[38;5;{codigo}m{texto}\x1b[0m" if activo else texto


def _fila(fila: str, activo: bool) -> str:
    """Una fila del sprite: dos caracteres por píxel, con o sin color."""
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
    """Una línea corta: tamaño, profundidad y bloque, sin el volcado de describe()."""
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
    return f"{miles} {t('parámetros', 'parameters')} · {cfg['n_layer']} {t('capas', 'layers')} · " \
           f"ctx {cfg['ctx']} · {bloque}"


def datos_del_modelo(weights: str, cfg: dict, meta: dict | None = None) -> list[str]:
    """Tres líneas de verdad: quién, qué modelo y qué pesos."""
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
    """El bloque completo: luna a la izquierda, datos a la derecha, aviso abajo."""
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
        t("Cambia con /modo, o arranca con --modo plan", "Change it with /mode, or start with --modo plan"),
        t("Ctrl+C vacía la línea; dos veces seguidas sale · Ctrl+D también",
          "Ctrl+C clears the line; twice in a row exits · Ctrl+D too"),
    ):
        salida.append(f"{barra} {texto}")
    return "\n".join(salida)
