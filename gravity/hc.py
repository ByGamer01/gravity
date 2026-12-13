"""mHC: manifold-constrained hyper-connections, la idea de DeepSeek V4.

Qué es, en una frase: en vez de **una** corriente residual hay `n` (4 en V4), y
cada subcapa las mezcla con matrices **doblemente estocásticas** en lugar de
sumar y ya.

    x_in  = Σ_i a_i · H_i                     a = softmax(pre_w)      (convexa)
    y     = F(x_in)                            F = atención o MoE
    H_i'  = Σ_j B_ij · H_j + c_i · y           c = softmax(post_w)

Por qué la restricción: por el teorema de Birkhoff, toda matriz doblemente
estocástica es combinación convexa de permutaciones, así que su norma espectral
es ≤ 1. Con `n` corrientes y decenas de capas, eso es lo que impide que la señal
crezca o se apague sin control. En V4 son 4 corrientes y el modelo tiene ~60
capas; aquí son 2, y por eso está disponible pero no es el modelo publicado:
falta profundidad para que la restricción signifique algo.

`B` se construye con **Sinkhorn** (normalizar filas y columnas por turnos, un
número fijo de veces) desde logits libres, y su gradiente se propaga por todas
las iteraciones. Eso último es la parte delicada y está comprobado con
diferencias finitas en float64.
"""

from __future__ import annotations

import numpy as np

from .backend import xp as np  # noqa: F811  (NumPy o CuPy)

EPS = 1e-8


# --------------------------------------------------------------------------- #
# Sinkhorn: logits -> matriz doblemente estocástica
# --------------------------------------------------------------------------- #
def sinkhorn(logits, iters=6):
    """Devuelve (B, cache). B es (n, n) con filas y columnas que suman 1."""
    B = np.exp(logits - logits.max())
    etapas = []
    for _ in range(iters):
        # filas
        S = B.sum(-1, keepdims=True)
        B = B / (S + EPS)
        etapas.append((0, S + EPS, B))
        # columnas
        S = B.sum(-2, keepdims=True)
        B = B / (S + EPS)
        etapas.append((1, S + EPS, B))
    cache = dict(exp=np.exp(logits - logits.max()), etapas=etapas)
    return B, cache


def sinkhorn_backward(dB, cache):
    """Gradiente respecto a los logits, deshaciendo cada normalización."""
    d = dB
    for eje, S, Y in reversed(cache["etapas"]):
        # Y = X / S con S = suma(X) por ese eje  ->  dX = (dY - (dY·Y) sum) / S
        if eje == 0:
            proy = (d * Y).sum(-1, keepdims=True)
        else:
            proy = (d * Y).sum(-2, keepdims=True)
        d = (d - proy) / S
    return d * cache["exp"]


# --------------------------------------------------------------------------- #
# Mezclas de las corrientes
# --------------------------------------------------------------------------- #
def _softmax(v):
    z = v - v.max()
    e = np.exp(z)
    return e / e.sum()


def pre_forward(H, pre_w):
    """x_in = Σ a_i H_i con a = softmax(pre_w). H: (n, B, T, D)."""
    a = _softmax(pre_w)
    x_in = (H * a[:, None, None, None]).sum(0)
    return x_in, dict(H=H, a=a)


def pre_backward(dx_in, cache, n):
    """Devuelve (dH, dpre_w)."""
    a = cache["a"]
    H = cache["H"]
    dH = dx_in[None] * a[:, None, None, None]
    da = (H * dx_in[None]).sum(axis=(1, 2, 3))
    dpre = a * (da - (a * da).sum())  # softmax backward
    return dH, dpre


def post_forward(H, y, B, post_w):
    """H_i' = Σ_j B_ij H_j + c_i y."""
    c = _softmax(post_w)
    Hn = (B[:, :, None, None, None] * H[None]).sum(1)
    Hn = Hn + c[:, None, None, None] * y[None]
    return Hn, dict(H=H, y=y, B=B, c=c)


def post_backward(dHn, cache):
    """Devuelve (dH, dy, dB, dpost_w)."""
    B, H, y, c = cache["B"], cache["H"], cache["y"], cache["c"]
    n = B.shape[0]
    dH = (dHn[:, None] * B[:, :, None, None, None]).sum(0)  # dH_j = Σ_i B_ij dHn_i
    dy = (dHn * c[:, None, None, None]).sum(0)
    dB = (H[None] * dHn[:, None]).sum(axis=(2, 3, 4))  # (n, n)
    dc = (dHn * y[None]).sum(axis=(1, 2, 3))
    dpost = c * (dc - (c * dc).sum())
    assert dB.shape == (n, n)
    return dH, dy, dB, dpost
