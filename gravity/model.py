"""Gravity: a very small byte-level Transformer written in plain NumPy.

No PyTorch, no JAX, no tokenizer files.  One dependency (NumPy), one model,
forward and backward hand-written, so the same code trains on a laptop and
runs on a Raspberry Pi with a few hundred megabytes of RAM.

Architecture (GPT-style, pre-norm, weight-tied head):

    bytes -> wte[idx] + wpe[pos]
          -> [LN -> causal attention -> +res -> LN -> MLP -> +res] * L
          -> LN -> logits = h @ wte.T
"""

from __future__ import annotations

import numpy as onp

from .backend import to_numpy
from .backend import xp as np

LN_EPS = 1e-5
NEG = np.float32(-1e30)
GELU_C = np.float32(onp.sqrt(2.0 / onp.pi))
GELU_K = np.float32(0.044715)
DEFAULTS = {
    "vocab": 256,
    "ctx": 128,
    "d_model": 128,
    "d_ff": 512,
    "n_layer": 3,
    "n_head": 4,
}

# Optional Kimi-K3-style block: a full-width shared expert plus routed experts
# that live in a narrow latent space (LatentMoE).  Off by default.
K3_DEFAULTS = {
    "arch": "gpt",
    "kda_heads": 2,
    "kda_dim": 32,
    "n_experts": 8,
    "moe_topk": 2,
    "d_latent": 48,
    "d_ff_expert": 96,
    "d_ff_shared": 256,
}
MOE_DEFAULTS = {
    "n_experts": 8,
    "moe_topk": 2,
    "d_latent": 48,
    "d_ff_expert": 96,
    "d_ff_shared": 256,
}


# --------------------------------------------------------------------------- #
# activations
# --------------------------------------------------------------------------- #
def gelu(x):
    """tanh approximation of GELU (the one GPT-2 uses). Returns (y, tanh_arg)."""
    inner = GELU_C * (x + GELU_K * x * x * x)
    t = np.tanh(inner)
    return 0.5 * x * (1.0 + t), t


def gelu_backward(dy, x, t):
    """d/dx of the tanh-GELU given the input and its cached tanh."""
    d_outer = 0.5 * (1.0 + t)
    d_inner = GELU_C * (1.0 + 3.0 * GELU_K * x * x)
    return dy * (d_outer + 0.5 * x * (1.0 - t * t) * d_inner)


def layernorm(x, g, b):
    mu = x.mean(-1, keepdims=True)
    xc = x - mu
    var = (xc * xc).mean(-1, keepdims=True)
    rs = 1.0 / np.sqrt(var + LN_EPS)
    xhat = xc * rs
    return xhat * g + b, (xhat, xc, rs, g)


def layernorm_backward(dy, cache):
    xhat, xc, rs, g = cache
    axes = tuple(range(dy.ndim - 1))
    dg = (dy * xhat).sum(axis=axes)
    db = dy.sum(axis=axes)
    dxhat = dy * g
    dxc = dxhat * rs
    n = xc.shape[-1]
    dvar = (dxhat * xc).sum(-1, keepdims=True) * (-0.5) * rs ** 3
    dmu = -dxc.sum(-1, keepdims=True) + dvar * (-2.0) * xc.mean(-1, keepdims=True)
    dx = dxc + dvar * 2.0 * xc / n + dmu / n
    return dx, dg, db


def softmax(x, axis=-1):
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


_MASKS: dict = {}


def causal_mask(ctx):
    m = _MASKS.get(ctx)

    if m is None:
        m = np.triu(np.full((ctx, ctx), NEG, dtype=np.float32), k=1)

        if hasattr(m, "setflags"):
            m.setflags(write=False)

        _MASKS[ctx] = m

    return m


def cross_entropy(logits, tgt, mask=None):
    """Mean token cross-entropy; tgt < 0 and mask == 0 are ignored."""
    lg = logits - logits.max(-1, keepdims=True)
    e = np.exp(lg)
    prob = e / e.sum(-1, keepdims=True)
    valid = tgt >= 0

    if mask is not None:
        valid = valid & mask.reshape(-1).astype(bool)

    n = max(int(valid.sum()), 1)
    rows = prob[np.arange(prob.shape[0]), np.clip(tgt, 0, prob.shape[1] - 1)]
    loss = -np.log(np.maximum(rows[valid], 1e-12)).sum() / n
    return float(loss), prob, valid, n


# --------------------------------------------------------------------------- #
# Kimi-K3-style mixture of experts, at 0.6M-parameter scale
# --------------------------------------------------------------------------- #
def moe_mlp_forward(params, k, h, cfg):
    """Full-width shared expert + top-k routed experts in a narrow latent space.

    out = shared(x) + W_up(sum_k w_k * expert_k(W_down x))
    """
    B, T, D = h.shape
    x = h.reshape(-1, D)
    N, K = cfg["n_experts"], cfg["moe_topk"]
    pre_s = x @ params[k + "sh1_w"] + params[k + "sh1_b"]
    act_s, t_s = gelu(pre_s)
    z_s = act_s @ params[k + "sh2_w"] + params[k + "sh2_b"]
    xlat = x @ params[k + "down_w"] + params[k + "down_b"]
    logits = x @ params[k + "gate_w"]
    part = np.argpartition(-logits, K - 1, axis=-1)[:, :K]
    wsel = softmax(np.take_along_axis(logits, part, axis=-1))
    acc = np.zeros_like(xlat)
    experts = []

    for e in range(N):
        hit = part == e
        tok = np.nonzero(hit.any(-1))[0]

        if tok.size == 0:
            experts.append(None)
            continue

        coef = (wsel * hit)[tok].sum(-1)
        pre = xlat[tok] @ params[k + f"e{e}.w1"] + params[k + f"e{e}.b1"]
        act, t = gelu(pre)
        ye = act @ params[k + f"e{e}.w2"] + params[k + f"e{e}.b2"]
        acc[tok] += coef[:, None] * ye
        experts.append((tok, coef, pre, t, act, ye))

    z = (z_s + acc @ params[k + "up_w"] + params[k + "up_b"]).reshape(B, T, D)
    cache = dict(x=x, xlat=xlat, pre_s=pre_s, t_s=t_s, act_s=act_s, acc=acc,
                 part=part, wsel=wsel, experts=experts)
    return z, cache


def moe_mlp_backward(params, k, cfg, c, dz_bt, g):
    B, T, D = dz_bt.shape
    dz = dz_bt.reshape(-1, D)
    x, xlat, part, wsel = c["x"], c["xlat"], c["part"], c["wsel"]
    g[k + "sh2_w"] = c["act_s"].T @ dz
    g[k + "sh2_b"] = dz.sum(0)
    dpre_s = gelu_backward(dz @ params[k + "sh2_w"].T, c["pre_s"], c["t_s"])
    g[k + "sh1_w"] = x.T @ dpre_s
    g[k + "sh1_b"] = dpre_s.sum(0)
    dx = dpre_s @ params[k + "sh1_w"].T
    g[k + "up_w"] = c["acc"].T @ dz
    g[k + "up_b"] = dz.sum(0)
    dacc = dz @ params[k + "up_w"].T
    dxlat = np.zeros_like(xlat)
    dsel = np.zeros(part.shape, np.float32)

    for e, ce in enumerate(c["experts"]):
        if ce is None:
            # an expert nobody routed to still needs a (zero) gradient for the optimiser
            for part_name in ("w1", "b1", "w2", "b2"):
                key = k + f"e{e}.{part_name}"
                g[key] = np.zeros_like(params[key])

            continue

        tok, coef, pre, t, act, ye = ce
        dcoef = (dacc[tok] * ye).sum(-1)
        dye = coef[:, None] * dacc[tok]
        g[k + f"e{e}.w2"] = act.T @ dye
        g[k + f"e{e}.b2"] = dye.sum(0)
        dpre = gelu_backward(dye @ params[k + f"e{e}.w2"].T, pre, t)
        g[k + f"e{e}.w1"] = xlat[tok].T @ dpre
        g[k + f"e{e}.b1"] = dpre.sum(0)
        dxlat[tok] += dpre @ params[k + f"e{e}.w1"].T
        dsel[tok] += dcoef[:, None] * (part[tok] == e)

    # softmax over the selected experts only (masked by construction); fancy indexing,
    # not put_along_axis, which CuPy only has from version 14
    dwsel = wsel * (dsel - (wsel * dsel).sum(-1, keepdims=True))
    dlogits = np.zeros((x.shape[0], cfg["n_experts"]), np.float32)
    dlogits[np.arange(dlogits.shape[0])[:, None], part] = dwsel
    g[k + "gate_w"] = x.T @ dlogits
    dx += dlogits @ params[k + "gate_w"].T
    g[k + "down_w"] = x.T @ dxlat
    g[k + "down_b"] = dxlat.sum(0)
    dx += dxlat @ params[k + "down_w"].T
    return dx.reshape(B, T, D)


# --------------------------------------------------------------------------- #
# parameters
# --------------------------------------------------------------------------- #
def init_params(cfg, seed=0):
    rng = np.random.default_rng(seed)
    V, T, D, F, L = cfg["vocab"], cfg["ctx"], cfg["d_model"], cfg["d_ff"], cfg["n_layer"]

    def mat(n, m, scale):
        if _SOLO_FORMAS:  # n_params: untouched memory, never actually committed by the OS
            return onp.empty((n, m), onp.float32)

        return (rng.standard_normal((n, m)) * scale).astype(np.float32)

    p = {
        "wte": mat(V, D, 0.02),
        # nope: no learned positions. They stay at zero and are not trained, so
        # order comes only from the KDA recurrence and context costs no parameters.
        "wpe": np.zeros((T, D), np.float32) if cfg.get("nope") else mat(T, D, 0.01),
        "lnf_g": np.ones(D, np.float32),
    }

    if cfg.get("arch") != "k3":
        p["lnf_b"] = np.zeros(D, np.float32)

    for i in range(L):
        k = f"l{i}."

        if cfg.get("arch") == "k3":
            p.update(_init_k3_layer(cfg, rng, k))
            continue

        p[k + "ln1_g"] = np.ones(D, np.float32)
        p[k + "ln1_b"] = np.zeros(D, np.float32)
        p[k + "attn_w"] = mat(D, 3 * D, 1.0 / np.sqrt(D))
        p[k + "attn_b"] = np.zeros(3 * D, np.float32)
        p[k + "proj_w"] = mat(D, D, 1.0 / np.sqrt(D) / np.sqrt(2 * L))
        p[k + "proj_b"] = np.zeros(D, np.float32)
        p[k + "ln2_g"] = np.ones(D, np.float32)
        p[k + "ln2_b"] = np.zeros(D, np.float32)

        if cfg.get("moe"):
            p.update({k + name: v for name, v in _init_moe(cfg, rng).items()})
        else:
            p[k + "fc_w"] = mat(D, F, 1.0 / np.sqrt(D))
            p[k + "fc_b"] = np.zeros(F, np.float32)
            p[k + "out_w"] = mat(F, D, 1.0 / np.sqrt(F) / np.sqrt(2 * L))
            p[k + "out_b"] = np.zeros(D, np.float32)

    return p


def _init_k3_layer(cfg, rng, k):
    """Kimi K3 block: KDA + RMSNorm + latent MoE with SiTU-GLU."""
    D = cfg["d_model"]
    H = cfg["kda_heads"]
    dk = cfg["kda_dim"]
    lat = cfg["d_latent"]
    N = cfg["n_experts"]
    Fe = cfg["d_ff_expert"]
    Fs = cfg["d_ff_shared"]

    def mat(n, m, scale):
        if _SOLO_FORMAS:  # n_params: untouched memory, never actually committed by the OS
            return onp.empty((n, m), onp.float32)

        return (rng.standard_normal((n, m)) * scale).astype(np.float32)

    q = {k + "ln1_g": np.ones(D, np.float32), k + "ln2_g": np.ones(D, np.float32)}
    q[k + "qkv_w"] = mat(D, 3 * H * dk, 1.0 / np.sqrt(D))
    q[k + "qkv_b"] = np.zeros(3 * H * dk, np.float32)
    q[k + "a_w"] = mat(D, H * dk, 1.0 / np.sqrt(D))
    q[k + "a_b"] = np.zeros(H * dk, np.float32)
    q[k + "b_w"] = mat(D, H, 1.0 / np.sqrt(D))
    q[k + "b_b"] = np.zeros(H, np.float32)
    q[k + "o_w"] = mat(H * dk, D, 1.0 / np.sqrt(H * dk) / np.sqrt(2))
    q[k + "o_b"] = np.zeros(D, np.float32)

    if cfg.get("hyper"):
        n = cfg["hyper"]

        for suf in ("", "2"):
            q[k + f"pre{suf}_w"] = np.zeros(n, np.float32)
            q[k + f"post{suf}_w"] = np.zeros(n, np.float32)
            q[k + f"mix{suf}_z"] = rng.standard_normal((n, n)).astype(np.float32) * 0.1

    q[k + "down_w"] = mat(D, lat, 1.0 / np.sqrt(D))
    q[k + "down_b"] = np.zeros(lat, np.float32)
    q[k + "router_w"] = mat(D, N, 1.0 / np.sqrt(D))

    if cfg.get("moe_balance"):
        q[k + "route_bias"] = np.zeros(N, np.float32)

    q[k + "sh_gate_w"] = mat(D, Fs, 1.0 / np.sqrt(D))
    q[k + "sh_up_w"] = mat(D, Fs, 1.0 / np.sqrt(D))
    q[k + "sh_out_w"] = mat(Fs, D, 1.0 / np.sqrt(Fs) / np.sqrt(2))
    q[k + "up_w"] = mat(lat, D, 1.0 / np.sqrt(lat) / np.sqrt(2))
    q[k + "up_b"] = np.zeros(D, np.float32)

    for e in range(N):
        q[k + f"e{e}.gate_w"] = mat(lat, Fe, 1.0 / np.sqrt(lat))
        q[k + f"e{e}.up_w"] = mat(lat, Fe, 1.0 / np.sqrt(lat))
        q[k + f"e{e}.out_w"] = mat(Fe, lat, 1.0 / np.sqrt(Fe) / np.sqrt(2))

    return q


def _init_moe(cfg, rng):
    D = cfg["d_model"]
    N = cfg["n_experts"]
    lat = cfg["d_latent"]
    Fe = cfg["d_ff_expert"]
    Fs = cfg["d_ff_shared"]

    def mat(n, m, scale):
        if _SOLO_FORMAS:  # n_params: untouched memory, never actually committed by the OS
            return onp.empty((n, m), onp.float32)

        return (rng.standard_normal((n, m)) * scale).astype(np.float32)

    q = {
        "gate_w": mat(D, N, 1.0 / np.sqrt(D)),
        "down_w": mat(D, lat, 1.0 / np.sqrt(D)),
        "down_b": np.zeros(lat, np.float32),
        "up_w": mat(lat, D, 1.0 / np.sqrt(lat)),
        "up_b": np.zeros(D, np.float32),
        "sh1_w": mat(D, Fs, 1.0 / np.sqrt(D)),
        "sh1_b": np.zeros(Fs, np.float32),
        "sh2_w": mat(Fs, D, 1.0 / np.sqrt(Fs)),
        "sh2_b": np.zeros(D, np.float32),
    }

    for e in range(N):
        q[f"e{e}.w1"] = mat(lat, Fe, 1.0 / np.sqrt(lat))
        q[f"e{e}.b1"] = np.zeros(Fe, np.float32)
        q[f"e{e}.w2"] = mat(Fe, lat, 1.0 / np.sqrt(Fe))
        q[f"e{e}.b2"] = np.zeros(lat, np.float32)

    return q


_SOLO_FORMAS = False


def n_params(cfg):
    """Sum of every parameter the model actually allocates.

    Without filling the matrices: for a 0.5B model, counting must not cost 2 GB of RAM.
    """
    global _SOLO_FORMAS
    _SOLO_FORMAS = True

    try:
        return int(sum(v.size for v in init_params(cfg).values()))
    finally:
        _SOLO_FORMAS = False


# --------------------------------------------------------------------------- #
# forward / backward
# --------------------------------------------------------------------------- #
def forward(params, cfg, idx, targets=None, mask=None, keep=True):
    """Returns (loss or None, logits, cache).  cache is consumed by backward.

    keep=False is for scoring only: the k3 block without mHC then keeps no layer's cache
    (~970 MiB at ctx 256 on the 0.5B) and backward is impossible. Other blocks ignore it.
    """
    D, H, L = cfg["d_model"], cfg["n_head"], cfg["n_layer"]
    Dh = D // H
    B, T = idx.shape
    wte = params["wte"]
    h = wte[idx] + params["wpe"][:T]
    cache = {"idx": idx, "mask": mask, "layers": []}

    if cfg.get("arch") == "k3":
        if cfg.get("hyper"):
            return _forward_k3_hc(params, cfg, idx, h, targets, mask)

        return _forward_k3(params, cfg, idx, h, targets, mask, keep)

    for i in range(L):
        k = f"l{i}."
        d = {}
        xn, ln1 = layernorm(h, params[k + "ln1_g"], params[k + "ln1_b"])
        x2 = xn.reshape(-1, D)
        qkv = x2 @ params[k + "attn_w"] + params[k + "attn_b"]
        q, kk, v = np.split(qkv, 3, axis=-1)
        q = q.reshape(B, T, H, Dh).transpose(0, 2, 1, 3)
        kk = kk.reshape(B, T, H, Dh).transpose(0, 2, 1, 3)
        v = v.reshape(B, T, H, Dh).transpose(0, 2, 1, 3)
        att = (q @ kk.transpose(0, 1, 3, 2)) * np.float32(1.0 / onp.sqrt(Dh))
        p = softmax(att + causal_mask(T)[:T, :T])
        o2 = (p @ v).transpose(0, 2, 1, 3).reshape(-1, D)
        y = (o2 @ params[k + "proj_w"] + params[k + "proj_b"]).reshape(B, T, D)
        d.update(ln1=ln1, q=q, k=kk, v=v, p=p, o2=o2, attn_in=x2, y=y)
        h = h + y
        xn2, ln2 = layernorm(h, params[k + "ln2_g"], params[k + "ln2_b"])

        if cfg.get("moe"):
            z, mlp_cache = moe_mlp_forward(params, k, xn2, cfg)
        else:
            x3 = xn2.reshape(-1, D)
            pre = x3 @ params[k + "fc_w"] + params[k + "fc_b"]
            act, t = gelu(pre)
            z = (act @ params[k + "out_w"] + params[k + "out_b"]).reshape(B, T, D)
            mlp_cache = dict(mlp_in=x3, pre=pre, t=t, act=act)

        d.update(ln2=ln2, mlp=mlp_cache, mlp_out=z)
        h = h + z
        cache["layers"].append(d)

    hf, lnf = layernorm(h, params["lnf_g"], params["lnf_b"])
    hf2 = hf.reshape(-1, D)
    logits = hf2 @ wte.T
    cache.update(hf2=hf2, lnf=lnf, logits=logits)

    if targets is None:
        return None, logits, cache

    loss, prob, valid, n = cross_entropy(logits, targets.reshape(-1), mask)
    cache.update(prob=prob, valid=valid, n=n)
    return loss, logits, cache


def _forward_k3(params, cfg, idx, h, targets, mask, keep=True):
    from . import k3

    D = cfg["d_model"]
    B, T = idx.shape
    layers = []

    for k in (f"l{i}." for i in range(cfg["n_layer"])):
        xn, c1 = k3.rmsnorm(h, params[k + "ln1_g"])
        y, ck = k3.kda_forward(params, k, xn, cfg, keep)
        h = h + y
        xn2, c2 = k3.rmsnorm(h, params[k + "ln2_g"])
        z, cm = k3.moe_forward(params, k, xn2, cfg, keep)
        h = h + z

        if keep:
            layers.append(dict(ln1=c1, kda=ck, ln2=c2, moe=cm))

    hf, cf = k3.rmsnorm(h, params["lnf_g"])
    hf2 = hf.reshape(-1, D)
    logits = hf2 @ params["wte"].T
    cache = {"idx": idx, "mask": mask, "layers": layers, "lnf": cf, "hf2": hf2,
             "arch": "k3"}

    if targets is None:
        return None, logits, cache

    loss, prob, valid, n = cross_entropy(logits, targets.reshape(-1), mask)
    cache.update(prob=prob, valid=valid, n=n)
    return loss, logits, cache


def _forward_k3_hc(params, cfg, idx, h, targets, mask):
    """The K3 block with mHC: `n` residual streams instead of one.

    Each sublayer reads a convex mix of the streams and writes its output
    spread across them; the streams are recombined with a doubly stochastic
    matrix (Sinkhorn), which is what bounds their spectral norm.
    """
    from . import hc, k3

    n = cfg["hyper"]
    D = cfg["d_model"]
    B, T = idx.shape
    H = np.repeat(h[None], n, axis=0)
    layers = []

    for k in (f"l{i}." for i in range(cfg["n_layer"])):
        x_in, cpre = hc.pre_forward(H, params[k + "pre_w"])
        xn, c1 = k3.rmsnorm(x_in, params[k + "ln1_g"])
        y, ck = k3.kda_forward(params, k, xn, cfg)
        B1, cs1 = hc.sinkhorn(params[k + "mix_z"], iters=cfg.get("hc_iters", 6))
        H, cpost = hc.post_forward(H, y, B1, params[k + "post_w"])
        x2, cpre2 = hc.pre_forward(H, params[k + "pre2_w"])
        xn2, c2 = k3.rmsnorm(x2, params[k + "ln2_g"])
        z, cm = k3.moe_forward(params, k, xn2, cfg)
        B2, cs2 = hc.sinkhorn(params[k + "mix2_z"], iters=cfg.get("hc_iters", 6))
        H, cpost2 = hc.post_forward(H, z, B2, params[k + "post2_w"])
        layers.append(dict(pre=cpre, ln1=c1, kda=ck, post=cpost, csink=cs1,
                           pre2=cpre2, ln2=c2, moe=cm, post2=cpost2, csink2=cs2))

    hf, cf = k3.rmsnorm(H.mean(0), params["lnf_g"])
    hf2 = hf.reshape(-1, D)
    logits = hf2 @ params["wte"].T
    cache = {"idx": idx, "mask": mask, "layers": layers, "lnf": cf, "hf2": hf2,
             "arch": "k3", "hyper": n}

    if targets is None:
        return None, logits, cache

    loss, prob, valid, n_tok = cross_entropy(logits, targets.reshape(-1), mask)
    cache.update(prob=prob, valid=valid, n=n_tok)
    return loss, logits, cache


def _backward_k3_hc(params, cfg, cache, targets):
    from . import hc, k3

    n = cache["hyper"]
    D = cfg["d_model"]
    tgt = targets.reshape(-1)
    valid, nn = cache["valid"], cache["n"]
    dlogits = cache["prob"]
    rows = np.arange(dlogits.shape[0])[valid]
    dlogits[rows, tgt[valid]] -= 1.0
    dlogits *= valid[:, None] / nn
    g = {}
    g["wte"] = dlogits.T @ cache["hf2"]
    Bat, Tat = cache["idx"].shape
    dh, dg = k3.rmsnorm_backward((dlogits @ params["wte"]).reshape(Bat, Tat, D), cache["lnf"])
    g["lnf_g"] = dg
    dH = np.repeat(dh[None] / n, n, axis=0)

    for i in reversed(range(cfg["n_layer"])):
        k = f"l{i}."
        d = cache["layers"][i]

        # second sublayer: H_out = post(H_in, z)
        dH_in, dz, dB2, dpost2 = hc.post_backward(dH, d["post2"])
        g[k + "post2_w"] = dpost2
        g[k + "mix2_z"] = hc.sinkhorn_backward(dB2, d["csink2"])
        dx2 = k3.moe_backward(params, k, d["moe"], dz, g)
        dxn2, dg2 = k3.rmsnorm_backward(dx2, d["ln2"])
        g[k + "ln2_g"] = dg2
        dH_pre2, dpre2 = hc.pre_backward(dxn2, d["pre2"], n)
        g[k + "pre2_w"] = dpre2
        dH = dH_in + dH_pre2

        # first sublayer
        dH_in, dy, dB1, dpost = hc.post_backward(dH, d["post"])
        g[k + "post_w"] = dpost
        g[k + "mix_z"] = hc.sinkhorn_backward(dB1, d["csink"])
        dxn, gk = k3.kda_backward(params, k, d["kda"], dy)
        g.update(gk)
        dln1, dg1 = k3.rmsnorm_backward(dxn, d["ln1"])
        g[k + "ln1_g"] = dg1
        dH_pre, dpre = hc.pre_backward(dln1, d["pre"], n)
        g[k + "pre_w"] = dpre
        dH = dH_in + dH_pre

    dh = dH.sum(0)
    idx = cache["idx"]
    dwte = np.zeros((cfg["vocab"], D), np.float32)
    np.add.at(dwte, idx.reshape(-1), dh.reshape(-1, D))
    g["wte"] += dwte
    dwpe = np.zeros_like(params["wpe"])
    dwpe[: idx.shape[1]] = dh.sum(0)
    g["wpe"] = dwpe
    return g


def backward(params, cfg, cache, targets):
    """Gradients of the mean cross-entropy with respect to every parameter."""
    D, H, L = cfg["d_model"], cfg["n_head"], cfg["n_layer"]
    Dh = D // H
    V = cfg["vocab"]
    idx, wte = cache["idx"], params["wte"]
    B, T = idx.shape

    if cache.get("arch") == "k3":
        if cache.get("hyper"):
            return _backward_k3_hc(params, cfg, cache, targets)

        return _backward_k3(params, cfg, cache, targets)

    tgt = targets.reshape(-1)
    valid = cache["valid"]
    n = cache["n"]
    dlogits = cache["prob"]
    rows = np.arange(dlogits.shape[0])[valid]
    dlogits[rows, tgt[valid]] -= 1.0
    dlogits *= valid[:, None] / n
    g = {}
    g["wte"] = dlogits.T @ cache["hf2"]
    dh, dg, db = layernorm_backward((dlogits @ wte).reshape(B, T, D), cache["lnf"])
    g["lnf_g"], g["lnf_b"] = dg, db

    for i in reversed(range(L)):
        k = f"l{i}."
        d = cache["layers"][i]

        # mlp:  h = h_prev + (gelu(h_prev @ fc_w + fc_b) @ out_w + out_b)
        dh2 = dh.reshape(-1, D)

        if cfg.get("moe"):
            dmid = moe_mlp_backward(params, k, cfg, d["mlp"], dh, g)
        else:
            g[k + "out_w"] = d["mlp"]["act"].T @ dh2
            g[k + "out_b"] = dh2.sum(0)
            dpre = gelu_backward(dh2 @ params[k + "out_w"].T, d["mlp"]["pre"], d["mlp"]["t"])
            g[k + "fc_w"] = d["mlp"]["mlp_in"].T @ dpre
            g[k + "fc_b"] = dpre.sum(0)
            dmid = (dpre @ params[k + "fc_w"].T).reshape(B, T, D)

        dxn2, dg, db = layernorm_backward(dmid, d["ln2"])
        g[k + "ln2_g"], g[k + "ln2_b"] = dg, db
        # dL/dh_mid: the residual plus everything the MLP sent back through LN2
        dh = dh + dxn2
        dy = dh.reshape(-1, D)

        # attention: h_mid = h_prev + (o2 @ proj_w + proj_b)
        g[k + "proj_w"] = d["o2"].T @ dy
        g[k + "proj_b"] = dy.sum(0)
        do = (dy @ params[k + "proj_w"].T).reshape(B, T, H, Dh).transpose(0, 2, 1, 3)
        p, q, kk, v = d["p"], d["q"], d["k"], d["v"]
        dp = do @ v.transpose(0, 1, 3, 2)
        dv = p.transpose(0, 1, 3, 2) @ do
        datt = p * (dp - (dp * p).sum(-1, keepdims=True)) * np.float32(1.0 / onp.sqrt(Dh))
        dq = (datt @ kk).transpose(0, 2, 1, 3).reshape(-1, D)
        dkk = (datt.transpose(0, 1, 3, 2) @ q).transpose(0, 2, 1, 3).reshape(-1, D)
        dv = dv.transpose(0, 2, 1, 3).reshape(-1, D)
        dqkv = np.concatenate([dq, dkk, dv], axis=-1)
        g[k + "attn_w"] = d["attn_in"].T @ dqkv
        g[k + "attn_b"] = dqkv.sum(0)
        dxn, dg, db = layernorm_backward((dqkv @ params[k + "attn_w"].T).reshape(B, T, D), d["ln1"])
        g[k + "ln1_g"], g[k + "ln1_b"] = dg, db
        dh = dh + dxn

    dwte = np.zeros((V, D), np.float32)
    np.add.at(dwte, idx.reshape(-1), dh.reshape(-1, D))
    g["wte"] += dwte
    dwpe = np.zeros_like(params["wpe"])
    dwpe[:T] = dh.sum(0)
    g["wpe"] = dwpe
    return g


def _backward_k3(params, cfg, cache, targets):
    from . import k3

    D = cfg["d_model"]
    idx = cache["idx"]
    B, T = idx.shape
    tgt = targets.reshape(-1)
    valid, n = cache["valid"], cache["n"]
    dlogits = cache["prob"]
    rows = np.arange(dlogits.shape[0])[valid]
    dlogits[rows, tgt[valid]] -= 1.0
    dlogits *= valid[:, None] / n
    g = {}
    g["wte"] = dlogits.T @ cache["hf2"]
    dh, dg = k3.rmsnorm_backward((dlogits @ params["wte"]).reshape(B, T, D), cache["lnf"])
    g["lnf_g"] = dg

    for i in reversed(range(cfg["n_layer"])):
        k = f"l{i}."
        layer = cache["layers"][i]

        # h_attn = h_mid + z
        dxn2 = k3.moe_backward(params, k, layer["moe"], dh, g)
        dln2, dg2 = k3.rmsnorm_backward(dxn2, layer["ln2"])
        g[k + "ln2_g"] = dg2
        dh = dh + dln2

        # h_mid = h_prev + y
        dxn, gk = k3.kda_backward(params, k, layer["kda"], dh)
        g.update(gk)
        dln1, dg1 = k3.rmsnorm_backward(dxn, layer["ln1"])
        g[k + "ln1_g"] = dg1
        dh = dh + dln1

    dwte = np.zeros((cfg["vocab"], D), np.float32)
    np.add.at(dwte, idx.reshape(-1), dh.reshape(-1, D))
    g["wte"] += dwte
    dwpe = np.zeros_like(params["wpe"])
    dwpe[:T] = dh.sum(0)
    g["wpe"] = dwpe
    return g


def loss_and_grads(params, cfg, idx, targets):
    loss, _, cache = forward(params, cfg, idx, targets)
    grads = backward(params, cfg, cache, targets)

    if cfg.get("nope"):
        grads["wpe"][:] = 0

    return loss, grads


# --------------------------------------------------------------------------- #
# generation
# --------------------------------------------------------------------------- #
def logits_last(params, cfg, idx):
    _, logits, _ = forward(params, cfg, idx)
    return logits.reshape(idx.shape[0], idx.shape[1], -1)[:, -1, :]


def next_token(last, temperature=0.8, top_k=None, rng=None):
    """Pick one byte id per row from (B, V) last-token logits."""
    if temperature <= 0:
        return last.argmax(-1)

    if rng is None:
        rng = onp.random.default_rng()

    z = onp.asarray(to_numpy(last)) / onp.float32(temperature)

    if top_k is not None and top_k < z.shape[-1]:
        kth = onp.partition(z, -top_k, axis=-1)[:, -top_k][:, None]
        z = onp.where(z < kth, onp.float32(-1e30), z)

    # z is on the host: NumPy's softmax, not the backend's (CuPy refuses host arrays).
    e = onp.exp(z - z.max(axis=-1, keepdims=True))
    cdf = onp.cumsum(e / e.sum(axis=-1, keepdims=True), axis=-1)
    u = rng.random((cdf.shape[0], 1)).astype(onp.float32)
    return onp.minimum((cdf < u).sum(-1), z.shape[-1] - 1)


def init_state(cfg, batch=1):
    """Per-layer KDA recurrent state. Does not grow with context: dk x dk."""
    from . import k3  # noqa: F401  (makes clear where the shape comes from)

    H, dk = cfg["kda_heads"], cfg["kda_dim"]
    return {
        "S": [np.zeros((batch, H, dk, dk), np.float32) for _ in range(cfg["n_layer"])],
        "pos": 0,
    }


def forward_step(params, cfg, tokens, state):
    """One more byte on top of the existing state: O(1) per token, not O(T).

    `tokens` is (B,) at the current position. Returns logits (B, vocab) and
    updates `state` in place. Only exists for the K3 block: it is the one with
    recurrent memory to carry.
    """
    from . import k3

    D = cfg["d_model"]
    B = int(np.asarray(tokens).shape[0])
    pos = min(state["pos"], cfg["ctx"] - 1)
    h = params["wte"][tokens] + params["wpe"][pos]
    h = h.reshape(B, 1, D)

    for i in range(cfg["n_layer"]):
        k = f"l{i}."
        xn, _ = k3.rmsnorm(h, params[k + "ln1_g"])
        y, S = k3.kda_step(params, k, xn, state["S"][i], cfg)
        state["S"][i] = S
        h = h + y
        xn2, _ = k3.rmsnorm(h, params[k + "ln2_g"])
        z, _ = k3.moe_forward(params, k, xn2, cfg)
        h = h + z

    hf, _ = k3.rmsnorm(h, params["lnf_g"])
    logits = hf.reshape(B, D) @ params["wte"].T
    state["pos"] = state["pos"] + 1
    return logits


def sample_stream(params, cfg, idx, max_new_tokens=64, temperature=0.8, top_k=None, seed=None):
    """Yield one byte id at a time; context is trimmed to cfg['ctx']."""
    rng = onp.random.default_rng(seed)
    ids = [int(i) for i in onp.asarray(to_numpy(idx)).reshape(-1)]

    if cfg.get("arch") == "k3":
        # Cheap path: the prefix is run once and then each byte costs O(1).
        state = init_state(cfg, batch=1)
        last = None

        for i in ids:
            last = forward_step(params, cfg, np.asarray([i], dtype=np.int64), state)

        for _ in range(max_new_tokens):
            nxt = int(next_token(last, temperature, top_k, rng)[0])
            ids.append(nxt)
            yield nxt
            last = forward_step(params, cfg, np.asarray([nxt], dtype=np.int64), state)

        return

    for _ in range(max_new_tokens):
        window = np.asarray([ids[-cfg["ctx"] :]], dtype=np.int64)
        last = logits_last(params, cfg, window)
        nxt = int(next_token(last, temperature, top_k, rng)[0])
        ids.append(nxt)
        yield nxt


def sample(params, cfg, idx, max_new_tokens=64, temperature=0.8, top_k=None, seed=None):
    """Autoregressive sampling from (B, T) byte ids.  Returns (B, T + n)."""
    out = onp.asarray(to_numpy(idx))

    if out.ndim == 2:
        out = out[:1]

    gen = sample_stream(params, cfg, out.reshape(-1), max_new_tokens, temperature, top_k, seed)
    new = onp.array(list(gen), dtype=onp.int64)
    return onp.concatenate([out.reshape(1, -1), new[None, :]], axis=1)
