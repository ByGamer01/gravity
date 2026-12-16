"""AdamW and friends, in twenty lines of NumPy."""

from __future__ import annotations

import math

from .backend import xp as np


class AdamW:
    def __init__(self, params, lr=3e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01):
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.wd = weight_decay
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, params, grads, lr=None):
        lr = self.lr if lr is None else lr
        self.t += 1
        c1 = 1.0 - self.b1 ** self.t
        c2 = 1.0 - self.b2 ** self.t

        for k, p in params.items():
            g = grads[k]
            self.m[k] *= self.b1
            self.m[k] += (1.0 - self.b1) * g
            self.v[k] *= self.b2
            self.v[k] += (1.0 - self.b2) * (g * g)
            upd = (self.m[k] / c1) / (np.sqrt(self.v[k] / c2) + self.eps)

            if self.wd and p.ndim == 2:
                p *= 1.0 - lr * self.wd

            p -= lr * upd


def clip_grads(grads, max_norm=1.0):
    total = 0.0

    for g in grads.values():
        total += float(np.sum(g * g))

    norm = float(np.sqrt(total))

    if norm > max_norm and norm > 0:
        scale = max_norm / (norm + 1e-6)

        for g in grads.values():
            g *= scale

    return norm


def cosine_lr(step, total, base_lr, warmup=50, min_ratio=0.05):
    if step < warmup:
        return base_lr * (step + 1) / max(warmup, 1)

    t = (step - warmup) / max(total - warmup, 1)
    t = min(max(t, 0.0), 1.0)
    return base_lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * t)))
