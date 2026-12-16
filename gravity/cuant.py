"""Pesos en int8 / int4 dentro de la RAM, multiplicados en enteros (como llama.cpp).

    python -m gravity sample ...                      # int8 (Q8_0), ~1.13 bytes por peso: por defecto
    GRAVITY_CUANT=q4 python -m gravity sample ...     # int4 (Q4_0), ~0.63 bytes por peso
    GRAVITY_CUANT=f32 python -m gravity sample ...    # float32, como antes

Sin esto, Gravity pasa todos los pesos a float32 al cargar (4 bytes por peso).
Con esto, cada matriz grande se queda en bloques de 32 valores con una escala
(los formatos Q8_0 y Q4_0 de los GGUF) y `x @ W` lo hace `cuant.c` en enteros,
con NEON en ARM. Las tablas `wte` y `wpe` también: se guardan igual y una fila
solo se pasa a float cuando se consulta. En float32 quedan solo los vectores
(ganancias de normalización y sesgos), menos del 0,1 % de los pesos, igual que
en los GGUF.

El C se compila solo la primera vez (hace falta `cc`, que Raspberry Pi OS trae)
y se guarda en `~/.cache/gravity/`. Si no hay compilador, se avisa y Gravity
sigue en float32 como siempre.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import subprocess
from pathlib import Path

import numpy as np

QK = 32
FUENTE = Path(__file__).with_name("cuant.c")
TIPOS = {"q8", "q4"}
POR_DEFECTO = "q8"  # medido: mismo examen y mismo bpb que float32, con 1/4 de la RAM
TABLAS = {"wte", "wpe"}  # se indexan por filas y `wte` además se multiplica traspuesta
_lib = None


def biblioteca():
    """El `cuant.c` compilado, o None si no se puede compilar."""
    global _lib
    if _lib is not None:
        return _lib or None
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "gravity"
    huella = hashlib.sha1(FUENTE.read_bytes() + platform.machine().encode()).hexdigest()[:12]
    so = cache / f"cuant-{huella}.so"
    if not so.exists():
        cache.mkdir(parents=True, exist_ok=True)
        temporal = so.with_suffix(f".{os.getpid()}.so")
        for cpu in (["-mcpu=native"], ["-march=native"], []):  # el primero que acepte el compilador
            orden = ["cc", "-O3", "-shared", "-fPIC", *cpu, str(FUENTE), "-o", str(temporal), "-lpthread", "-lm"]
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
                              ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    _lib = lib
    return lib


def cuantiza(w: np.ndarray, tipo: str):
    """W (K, N) en float -> (bloques, escalas) con cada columna seguida, como la lee el C."""
    K, N = w.shape
    kp = -(-K // QK) * QK  # K no múltiplo de 32: se rellena con ceros, que no suman nada
    b = np.zeros((N, kp), np.float32)
    b[:, :K] = w.T
    b = b.reshape(N, kp // QK, QK)
    if tipo == "q8":
        d = np.abs(b).max(-1) / 127.0
        q = np.rint(b / np.where(d == 0, 1, d)[..., None]).astype(np.int8)
        return q.reshape(N, -1), d.astype(np.float32)
    # Q4_0 de ggml: el valor de mayor módulo cae justo en -8, así se usa el rango entero
    mx = np.take_along_axis(b, np.abs(b).argmax(-1)[..., None], -1)[..., 0]
    d = mx / -8.0
    q = np.clip(np.rint(b / np.where(d == 0, 1, d)[..., None]) + 8, 0, 15).astype(np.uint8)
    return (q[..., :16] | (q[..., 16:] << 4)).reshape(N, -1), d.astype(np.float32)


class QMatriz:
    """Una matriz (K, N) en Q8_0 o Q4_0 que se multiplica con `x @ W`."""

    __array_ufunc__ = None  # que NumPy le deje `x @ W` a __rmatmul__

    def __init__(self, w, tipo: str, hilos: int | None = None):
        self.shape = tuple(w.shape)
        self.ndim = 2
        self.tipo = tipo
        self.q, self.d = cuantiza(np.asarray(w), tipo)
        self.kp = self.d.shape[1] * QK
        self.hilos = hilos or min(os.cpu_count() or 1, 4)  # la Pi tiene 4 núcleos
        self._q, self._d = self.q.ctypes.data, self.d.ctypes.data  # punteros fijos: .ctypes cuesta en cada llamada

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
    """Filas (n, K/32 bloques) de vuelta a float32: la inversa de `cuantiza`, columna a columna."""
    if tipo == "q8":
        v = q.reshape(len(q), -1, QK).astype(np.float32)
    else:
        b = q.reshape(len(q), -1, QK // 2)
        v = np.concatenate([b & 0x0F, b >> 4], -1).astype(np.float32) - 8
    return (v * d[..., None]).reshape(len(q), -1)


class QTabla:
    """Una tabla (V, D) en Q8_0/Q4_0: `t[ids]` saca filas en float y `h @ t.T` multiplica en enteros."""

    def __init__(self, w, tipo: str):
        self.T = QMatriz(np.asarray(w).T, tipo)  # columnas de W.T = filas de W, así ya está como la lee el C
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
    """"q8", "q4" o None: lo pedido (o GRAVITY_CUANT; q8 por defecto), si además el C compila.

    `GRAVITY_CUANT=f32` vuelve a float32 (para comparar o depurar).
    """
    tipo = (tipo or os.environ.get("GRAVITY_CUANT") or POR_DEFECTO).strip().lower()
    return tipo if tipo in TIPOS and biblioteca() is not None else None


def _cuantiza_uno(k, w, tipo):
    if getattr(w, "ndim", 0) != 2:
        return w  # vectores: se quedan en float32
    return QTabla(w, tipo) if k in TABLAS else QMatriz(w, tipo)


def cargar(z, tipo: str) -> dict:
    """Un .npz abierto (int8 por matriz + escala) a QMatriz, leyendo un array cada vez.

    Así el pico de RAM es lo ya cuantizado más una sola matriz en float, no el modelo entero.
    """
    params = {}
    nombres = set(z.files)
    for k in sorted(n for n in nombres if not n.endswith("__scale") and not n.startswith("__")):
        w = z[k]
        escala = z[k + "__scale"] if k + "__scale" in nombres else None
        w = w.astype(np.float32) * np.float32(escala) if escala is not None else w.astype(np.float32)
        params[k] = _cuantiza_uno(k, w, tipo)
    return params


def aplicar(params: dict, tipo: str | None = None) -> dict:
    """Cambia en el sitio las matrices por QMatriz/QTabla (q8 salvo que se pida otra cosa).

    Solo para inferencia: aprender necesita los pesos en float.
    """
    tipo = tipo_pedido(tipo)
    if tipo:
        for k, w in list(params.items()):
            params[k] = _cuantiza_uno(k, w, tipo)  # la float32 se libera al soltar la referencia
    return params
