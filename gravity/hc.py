"""mHC: manifold-constrained hyper-connections, the DeepSeek V4 idea.

In one sentence: instead of **one** residual stream there are `n` (4 in V4),
and each sublayer mixes them with **doubly stochastic** matrices instead of a
plain sum.

    x_in  = Σ_i a_i · H_i                     a = softmax(pre_w)      (convex)
    y     = F(x_in)                            F = attention or MoE
    H_i'  = Σ_j B_ij · H_j + c_i · y           c = softmax(post_w)

Why the constraint: by Birkhoff's theorem every doubly stochastic matrix is a
convex combination of permutations, so its spectral norm is ≤ 1. With `n`
streams and dozens of layers, that is what keeps the signal from growing or
vanishing uncontrollably. V4 uses 4 streams and ~60 layers; here there are 2,
which is why it is available but not the published model: there is not enough
depth for the constraint to matter.

`B` is built with **Sinkhorn** (alternately normalizing rows and columns a
fixed number of times) from free logits, and its gradient is propagated
through every iteration. That last part is the delicate one and is verified
with finite differences in float64.
"""

from __future__ import annotations

import numpy as np

from .backend import xp as np  # noqa: F811  (NumPy or CuPy)

EPS = 1e-8


# --------------------------------------------------------------------------- #
# Sinkhorn: logits -> doubly stochastic matrix
# --------------------------------------------------------------------------- #
def sinkhorn(logits, iters=6):
    """Returns (B, cache). B is (n, n) with rows and columns summing to 1."""
    B = np.exp(logits - logits.max())
    etapas = []

    for _ in range(iters):
        # rows
        S = B.sum(-1, keepdims=True)
        B = B / (S + EPS)
        etapas.append((0, S + EPS, B))
        # columns
        S = B.sum(-2, keepdims=True)
        B = B / (S + EPS)
        etapas.append((1, S + EPS, B))

    cache = dict(exp=np.exp(logits - logits.max()), etapas=etapas)
    return B, cache


def sinkhorn_backward(dB, cache):
    """Gradient w.r.t. the logits, undoing each normalization in turn."""
    d = dB

    for eje, S, Y in reversed(cache["etapas"]):
        # Y = X / S with S = sum(X) along that axis  ->  dX = (dY - (dY·Y) sum) / S
        if eje == 0:
            proy = (d * Y).sum(-1, keepdims=True)
        else:
            proy = (d * Y).sum(-2, keepdims=True)

        d = (d - proy) / S

    return d * cache["exp"]


# --------------------------------------------------------------------------- #
# Stream mixing
# --------------------------------------------------------------------------- #
def _softmax(v):
    z = v - v.max()
    e = np.exp(z)
    return e / e.sum()


def pre_forward(H, pre_w):
    """x_in = Σ a_i H_i with a = softmax(pre_w). H: (n, B, T, D)."""
    a = _softmax(pre_w)
    x_in = (H * a[:, None, None, None]).sum(0)
    return x_in, dict(H=H, a=a)


def pre_backward(dx_in, cache, n):
    """Returns (dH, dpre_w)."""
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
    """Returns (dH, dy, dB, dpost_w)."""
    B, H, y, c = cache["B"], cache["H"], cache["y"], cache["c"]
    n = B.shape[0]
    dH = (dHn[:, None] * B[:, :, None, None, None]).sum(0)  # dH_j = Σ_i B_ij dHn_i
    dy = (dHn * c[:, None, None, None]).sum(0)
    dB = (H[None] * dHn[:, None]).sum(axis=(2, 3, 4))  # (n, n)
    dc = (dHn * y[None]).sum(axis=(1, 2, 3))
    dpost = c * (dc - (c * dc).sum())
    assert dB.shape == (n, n)
    return dH, dy, dB, dpost
