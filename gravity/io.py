"""Weight files: one .npz per checkpoint, int8 + per-tensor scale.

A 0.6M-parameter model is ~640 kB here instead of 2.5 MB in float32, which
matters when the whole point is to git-clone it into a Raspberry Pi.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from .backend import is_gpu, to_numpy, xp
from .model import init_params, n_params

META_KEY = "__meta__"
CANDIDATE_NAME = "weights/gravity.npz"
QUANT_MIN_SIZE = 512


def resolve_weights(path=None) -> Path:
    """Find the checkpoint: --weights, $GRAVITY_WEIGHTS, ./weights, or the repo.

    The last candidate is what makes `gravity "Hola"` work from any directory
    once the package is installed from a checkout.
    """
    if path:
        return Path(path)

    env = os.environ.get("GRAVITY_WEIGHTS")

    if env:
        return Path(env)

    here = Path(__file__).resolve().parent

    for candidate in (
        Path(CANDIDATE_NAME),
        Path.cwd() / CANDIDATE_NAME,
        here.parent / CANDIDATE_NAME,
    ):
        if candidate.exists():
            return candidate

    raise SystemExit(
        f"no encuentro los pesos ({CANDIDATE_NAME}).\n"
        "Pasa --weights ruta/al/modelo.npz, define GRAVITY_WEIGHTS, "
        "o ejecuta el comando desde el repositorio."
    )


def _should_quantize(name: str, arr: np.ndarray) -> bool:
    return arr.ndim == 2 and arr.size >= QUANT_MIN_SIZE


def quantize(params: dict) -> dict:
    out = {}

    for name, raw in params.items():
        arr = to_numpy(raw)

        if _should_quantize(name, arr):
            scale = float(np.abs(arr).max()) / 127.0 or 1e-8
            q = np.clip(np.round(arr / scale), -127, 127).astype(np.int8)
            out[name] = q
            out[name + "__scale"] = np.float32(scale)
        else:
            out[name] = arr.astype(np.float32)

    return out


def dequantize(arrays) -> dict:
    """Float32 params; `arrays` may be an open .npz, then read one array at a time."""
    params = {}

    for name, arr in arrays.items():
        if name.endswith("__scale") or name == META_KEY:
            continue

        if name + "__scale" in arrays:
            params[name] = (
                arr.astype(np.float32) * float(arrays[name + "__scale"])
            ).astype(np.float32)
        else:
            params[name] = np.asarray(arr, dtype=np.float32)

    return params


def save(path, params: dict, cfg: dict, meta: dict | None = None,
         quantize_weights: bool = True) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if quantize_weights:
        payload = quantize(params)
    else:
        payload = {k: to_numpy(v).astype(np.float32) for k, v in params.items()}

    info = {"cfg": cfg, "params": int(sum(v.size for v in params.values())), **(meta or {})}
    payload[META_KEY] = np.array(json.dumps(info, ensure_ascii=False))
    # Atomic write: the automatic loop saves while another session may be
    # opening the checkpoint, and a half-written .npz reads as corrupt.
    temporal = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(temporal, **payload)
    os.replace(temporal, path)
    return path


# A tiny model with the same structure is enough to know which keys a checkpoint
# must have: names depend on layers and experts, not on widths.
DIMINUTO = {"vocab": 4, "ctx": 2, "d_model": 4, "d_ff": 4, "d_latent": 4, "d_ff_expert": 4,
            "d_ff_shared": 4, "kda_dim": 4}


def read_meta(path) -> dict:
    """The __meta__ entry alone: an .npz member is only read when asked for."""
    with np.load(Path(path), allow_pickle=False) as z:
        return json.loads(str(z[META_KEY]) if META_KEY in z.files else "{}") or {}


def load(path, quantized: bool | None = None, cuant: str | None = None, gpu: bool = True):
    """Returns (params, cfg, meta).

    With `cuant` ("q8" or "q4") each matrix is converted to int8/int4 as it is
    read, so the full model is never held in float32 (see gravity/cuant.py).
    With the CuPy backend the float weights go to the GPU, where the NumPy code needs
    them, unless `gpu=False` (torch_train converts them itself and needs no CuPy copy).
    """
    meta = read_meta(path)

    with np.load(Path(path), allow_pickle=False) as z:
        if cuant:  # one at a time from the file: never all in RAM at once
            from .cuant import cargar
            params = cargar(z, cuant)
        else:
            params = dequantize(z)

            if gpu and is_gpu():
                params = {k: xp.asarray(v) for k, v in params.items()}

    cfg = meta.get("cfg") or dict(DEFAULTS_FALLBACK)
    # ints stay ints; "arch" is a string and a real float (moe_balance = 0.01)
    # must survive the roundtrip too, or int() turns it into 0.
    cfg = {k: _as_int_or_value(v) for k, v in cfg.items()}
    missing = set(init_params({**cfg, **DIMINUTO}).keys()) - set(params.keys())

    if missing:
        raise ValueError(f"checkpoint {path} lacks parameters: {sorted(missing)[:6]}")

    return params, cfg, meta


def size_report(path) -> dict:
    path = Path(path)
    return {
        "file_bytes": path.stat().st_size,
        "params": read_meta(path).get("params"),
    }


DEFAULTS_FALLBACK = {
    "vocab": 256,
    "ctx": 128,
    "d_model": 128,
    "d_ff": 512,
    "n_layer": 3,
    "n_head": 4,
}


def _as_int_or_value(v):
    """Config values are ints, except "arch" (a string) and real floats (γ)."""
    if isinstance(v, bool):
        return int(v)

    if isinstance(v, (int, float)) and float(v).is_integer():
        return int(v)

    return v


def make_defaults(cfg):
    base = dict(DEFAULTS_FALLBACK)
    base.update({k: _as_int_or_value(v) for k, v in cfg.items()})
    return base


def describe(cfg) -> str:
    cfg = make_defaults(cfg)
    text = (
        f"d_model={cfg['d_model']} layers={cfg['n_layer']} heads={cfg['n_head']} "
        f"ctx={cfg['ctx']} params={n_params(cfg):,}"
    )

    if cfg.get("moe"):
        text += (
            f" | moe {cfg['n_experts']} experts, top-{cfg['moe_topk']}, "
            f"latent {cfg['d_latent']}, shared {cfg['d_ff_shared']}"
        )

    if cfg.get("arch") == "k3":
        text += (
            f" | k3 KDA {cfg['kda_heads']}x{cfg['kda_dim']} + SiTU-GLU"
            " (sin Attention Residuals: ver README)"
        )

    if cfg.get("moe_balance"):
        text += f" | equilibrado DeepSeek V3 γ={cfg['moe_balance']:g}"

    if cfg.get("hyper"):
        text += f" | mHC {cfg['hyper']} corrientes residuales"

    return text
