"""int8 / int4 weights kept in RAM and multiplied in integer arithmetic (as in llama.cpp).

    python -m gravity sample ...                      # int8 (Q8_0), ~1.13 bytes per weight: default
    GRAVITY_QUANT=q4 python -m gravity sample ...     # int4 (Q4_0), ~0.63 bytes per weight
    GRAVITY_QUANT=f32 python -m gravity sample ...    # float32, previous behaviour

Without this, Gravity converts all weights to float32 on load (4 bytes per weight).
With it, each large matrix stays in blocks of 32 values with one scale
(the GGUF Q8_0 and Q4_0 formats) and `x @ W` is computed by `cuant.c` in integers,
with NEON on ARM. The `wte` and `wpe` tables too: they are stored the same way and a
row is only converted to float when looked up. Only the vectors stay in float32
(normalization gains and biases), under 0.1 % of the weights, as in GGUF.

The C code is compiled on first use (requires `cc`, which Raspberry Pi OS ships)
and cached in `~/.cache/gravity/`. Without a compiler, a warning is printed and
Gravity falls back to float32.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import subprocess
from pathlib import Path

import numpy as np

from .backend import is_gpu

# POR_DEFECTO: measured, same exam score and bpb as float32 with 1/4 of the RAM.
# TABLAS: indexed by row; `wte` is also multiplied transposed.
QK = 32
FUENTE = Path(__file__).with_name("cuant.c")
TIPOS = {"q8", "q4"}
POR_DEFECTO = "q8"
TABLAS = {"wte", "wpe"}
_lib = None


def biblioteca():
    """The compiled `cuant.c`, or None if it cannot be compiled."""
    global _lib

    if _lib is not None:
        return _lib or None

    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "gravity"
    huella = hashlib.sha1(FUENTE.read_bytes() + platform.machine().encode()).hexdigest()[:12]
    so = cache / f"cuant-{huella}.so"

    if not so.exists():
        cache.mkdir(parents=True, exist_ok=True)
        temporal = so.with_suffix(f".{os.getpid()}.so")

        for cpu in (["-mcpu=native"], ["-march=native"], []):  # first set the compiler accepts
            orden = ["cc", "-O3", "-shared", "-fPIC", *cpu, str(FUENTE), "-o", str(temporal),
                     "-lpthread", "-lm"]

            try:
                if subprocess.run(orden, capture_output=True).returncode == 0:
                    os.replace(temporal, so)
                    break
            except FileNotFoundError:
                break

    if not so.exists():
        print("gravity: no se pudo compilar cuant.c (¿falta cc?); sigo con float32")
        _lib = False
        return None

    lib = ctypes.CDLL(str(so))
    lib.gv_matmul.restype = ctypes.c_int
    lib.gv_matmul.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                              ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                              ctypes.c_void_p]
    _lib = lib
    return lib


def cuantiza(w: np.ndarray, tipo: str):
    """W (K, N) in float -> (blocks, scales), each column contiguous, as the C code reads it."""
    # K not a multiple of 32: zero-padded, zeros contribute nothing.
    K, N = w.shape
    kp = -(-K // QK) * QK
    b = np.zeros((N, kp), np.float32)
    b[:, :K] = w.T
    b = b.reshape(N, kp // QK, QK)

    if tipo == "q8":
        d = np.abs(b).max(-1) / 127.0
        q = np.rint(b / np.where(d == 0, 1, d)[..., None]).astype(np.int8)
        return q.reshape(N, -1), d.astype(np.float32)

    # ggml Q4_0: the largest-magnitude value maps exactly to -8, so the full range is used
    mx = np.take_along_axis(b, np.abs(b).argmax(-1)[..., None], -1)[..., 0]
    d = mx / -8.0
    q = np.clip(np.rint(b / np.where(d == 0, 1, d)[..., None]) + 8, 0, 15).astype(np.uint8)
    return (q[..., :16] | (q[..., 16:] << 4)).reshape(N, -1), d.astype(np.float32)


class QMatriz:
    """A (K, N) matrix in Q8_0 or Q4_0, multiplied with `x @ W`."""

    __array_ufunc__ = None  # make NumPy defer `x @ W` to __rmatmul__

    def __init__(self, w, tipo: str, hilos: int | None = None):
        # The Pi has 4 cores; the pointers are cached because `.ctypes` is costly on every call.
        self.shape = tuple(w.shape)
        self.ndim = 2
        self.tipo = tipo
        self.q, self.d = cuantiza(np.asarray(w), tipo)
        self.kp = self.d.shape[1] * QK
        self.hilos = hilos or min(os.cpu_count() or 1, 4)
        self._q, self._d = self.q.ctypes.data, self.d.ctypes.data

    @property
    def nbytes(self) -> int:
        return self.q.nbytes + self.d.nbytes

    def __rmatmul__(self, x):
        x = np.ascontiguousarray(x, dtype=np.float32)
        K, N = self.shape
        lead = x.shape[:-1]
        x2 = x.reshape(-1, K)

        if self.kp != K:
            x2 = np.pad(x2, ((0, 0), (0, self.kp - K)))

        y = np.empty((x2.shape[0], N), np.float32)
        r = biblioteca().gv_matmul(x2.ctypes.data, x2.shape[0], self.kp, self._q, self._d,
                                   N, int(self.tipo == "q4"), self.hilos, y.ctypes.data)

        if r:
            raise RuntimeError(f"cuant.c falló ({r})")

        return y.reshape(*lead, N)


def descuantiza(q: np.ndarray, d: np.ndarray, tipo: str) -> np.ndarray:
    """Rows (n, K/32 blocks) back to float32: the inverse of `cuantiza`, column by column."""
    if tipo == "q8":
        v = q.reshape(len(q), -1, QK).astype(np.float32)
    else:
        b = q.reshape(len(q), -1, QK // 2)
        v = np.concatenate([b & 0x0F, b >> 4], -1).astype(np.float32) - 8

    return (v * d[..., None]).reshape(len(q), -1)


class QTabla:
    """A (V, D) table in Q8_0/Q4_0.

    `t[ids]` returns float rows and `h @ t.T` multiplies in integers.
    """

    def __init__(self, w, tipo: str):
        # Columns of W.T = rows of W, already in the layout the C code reads.
        self.T = QMatriz(np.asarray(w).T, tipo)
        self.shape = tuple(w.shape)
        self.ndim = 2

    @property
    def nbytes(self) -> int:
        return self.T.nbytes

    def __getitem__(self, idx):
        filas = np.arange(self.shape[0])[idx]
        plano = np.atleast_1d(filas).reshape(-1)
        out = descuantiza(self.T.q[plano], self.T.d[plano], self.T.tipo)[:, : self.shape[1]]
        return out.reshape(*np.shape(filas), self.shape[1])


def tipo_pedido(tipo: str | None = None) -> str | None:
    """"q8", "q4" or None: the requested type, if the C code compiles.

    The type comes from the argument or GRAVITY_QUANT; q8 by default.

    `GRAVITY_QUANT=f32` reverts to float32 (for comparison or debugging). Never on the GPU:
    these kernels are C on the CPU, so there the weights stay float32.
    """
    tipo = (tipo or os.environ.get("GRAVITY_QUANT") or POR_DEFECTO).strip().lower()
    return tipo if tipo in TIPOS and not is_gpu() and biblioteca() is not None else None


def _cuantiza_uno(k, w, tipo):
    if getattr(w, "ndim", 0) != 2:
        return w  # vectors stay in float32

    return QTabla(w, tipo) if k in TABLAS else QMatriz(w, tipo)


def cargar(z, tipo: str) -> dict:
    """An open .npz (int8 per matrix + scale) to QMatriz, reading one array at a time.

    Peak RAM is the already-quantized part plus a single float matrix, not the whole model.
    """
    params = {}
    nombres = set(z.files)

    for k in sorted(n for n in nombres if not n.endswith("__scale") and not n.startswith("__")):
        w = z[k]
        escala = z[k + "__scale"] if k + "__scale" in nombres else None
        w = (w.astype(np.float32) * np.float32(escala) if escala is not None
             else w.astype(np.float32))
        params[k] = _cuantiza_uno(k, w, tipo)

    return params


def aplicar(params: dict, tipo: str | None = None) -> dict:
    """Replace matrices in place with QMatriz/QTabla (q8 unless another type is requested).

    Inference only: training needs float weights.
    """
    tipo = tipo_pedido(tipo)

    if tipo:
        for k, w in list(params.items()):
            # the float32 array is freed when the reference is dropped
            params[k] = _cuantiza_uno(k, w, tipo)

    return params
