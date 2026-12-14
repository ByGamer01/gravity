"""Kimi K3 at 0.6M parameters: KDA + Stable LatentMoE with SiTU-GLU.

What is here, and what is not, because the difference matters:

  * **Kimi Delta Attention (KDA)** — implemented.  Linear attention with the
    delta rule, in recurrent form (one token at a time):
        S_t = (I - beta_t k_t k_t^T) Diag(alpha_t) S_{t-1} + beta_t k_t v_t^T
        o_t = q_t^T S_t
    Constant-size state, no softmax, no KV cache.  K3's chunked kernels are a
    speed trick for GPUs, not a different function.
  * **Stable LatentMoE** — implemented.  A full-width shared expert plus top-k
    routed experts working in a narrow latent space, behind shared W_down /
    W_up projections.
  * **SiTU-GLU** — implemented.  Bounded gate and up branches
    (beta1*tanh(x/beta1) * sigmoid, beta2*tanh(x/beta2)); K3 uses it so the
    routed path, which stacks four matmuls, cannot blow up.
  * **Auxiliary-loss-free balancing (DeepSeek V3)** — optional
    (`cfg["moe_balance"] = γ`).  A per-expert bias is added to the router
    logits only to choose the top-k, never to the gate weights; after each
    training step it moves by γ·sign(mean_load − load).  No extra loss term.
  * **Attention Residuals** — NOT implemented.  It needs depth to pay off
    (K3 divides 60-odd layers into 8 blocks); with 3 layers it is a rounding
    error, and pretending otherwise would be worse than leaving it out.

Everything below is verified by finite differences in float64
(tests/test_k3.py): the delta rule, the bounded activation, the router.
"""

from __future__ import annotations

import numpy as np

from .backend import xp as np  # noqa: F811  (NumPy or CuPy)
from .model import softmax

EPS = 1e-6
BETA1 = np.float32(4.0)
BETA2 = np.float32(25.0)

KDA_DEFAULTS = {"kda_heads": 2, "kda_dim": 32}


# --------------------------------------------------------------------------- #
# RMSNorm
# --------------------------------------------------------------------------- #
def rmsnorm(x, g):
    ms = (x * x).mean(-1, keepdims=True)
    rs = 1.0 / np.sqrt(ms + EPS)
    return x * rs * g, (x, rs, g)


def rmsnorm_backward(dy, cache):
    x, rs, g = cache
    axes = tuple(range(dy.ndim - 1))
    dg = (dy * x * rs).sum(axis=axes)
    dxhat = dy * g
    n = x.shape[-1]
    dot = (dxhat * x).sum(-1, keepdims=True)
    dx = dxhat * rs - x * (rs ** 3) * dot / n
    return dx, dg


# --------------------------------------------------------------------------- #
# SiTU-GLU
# --------------------------------------------------------------------------- #
def situ_glu(x, w_gate, w_up, w_out):
    gp = x @ w_gate
    up_pre = x @ w_up
    tg = np.tanh(gp / BETA1)
    s = 0.5 * (1.0 + np.tanh(gp / np.float32(2.0)))
    gate = BETA1 * tg * s
    up = BETA2 * np.tanh(up_pre / BETA2)
    act = gate * up
    return act @ w_out, dict(gp=gp, up_pre=up_pre, gate=gate, up=up, act=act, x=x,
                             w_gate=w_gate, w_up=w_up, w_out=w_out)


def situ_glu_backward(dout, c):
    g = {}
    g["out_w"] = c["act"].T @ dout
    dh = dout @ c["w_out"].T
    gp, up_pre = c["gp"], c["up_pre"]
    tg = np.tanh(gp / BETA1)
    s = 0.5 * (1.0 + np.tanh(gp / np.float32(2.0)))
    # gate = BETA1 * tanh(gp/BETA1) * sigmoid(gp)  ->  d/dgp =
    #   (1 - tanh^2) * sigmoid  +  BETA1 * tanh * sigmoid * (1 - sigmoid)
    dgate_dgp = (1.0 - tg * tg) * s + BETA1 * tg * s * (1.0 - s)
    dgp = dh * c["up"] * dgate_dgp
    dup_pre = dh * c["gate"] * (1.0 - np.tanh(up_pre / BETA2) ** 2)
    g["gate_w"] = c["x"].T @ dgp
    g["up_w"] = c["x"].T @ dup_pre
    dx = dgp @ c["w_gate"].T + dup_pre @ c["w_up"].T
    return dx, g


# --------------------------------------------------------------------------- #
# Kimi Delta Attention
# --------------------------------------------------------------------------- #
def _l2norm(x, eps=1e-6):
    """Unit-norm vectors along the last axis; returns (normalised, norms)."""
    n = np.sqrt((x * x).sum(-1, keepdims=True) + eps)
    return x / n, n


def _l2norm_backward(dx, x_hat, norm):
    """dx for x given the gradient of x_hat = x / ||x||."""
    proj = (dx * x_hat).sum(-1, keepdims=True)
    return (dx - x_hat * proj) / norm


def kda_forward(params, p, x, cfg):
    B, T, D = x.shape
    H, dk = cfg["kda_heads"], cfg["kda_dim"]
    qkv = (x @ params[p + "qkv_w"] + params[p + "qkv_b"]).reshape(B, T, 3, H, dk)
    q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
    alpha = 1.0 / (1.0 + np.exp(-(x @ params[p + "a_w"] + params[p + "a_b"]))).reshape(B, T, H, dk)
    beta = 1.0 / (1.0 + np.exp(-(x @ params[p + "b_w"] + params[p + "b_b"]))).reshape(B, T, H, 1)
    # The delta rule is only stable with unit-norm keys: (I - beta k k^T) has
    # eigenvalue 1 - beta along k and 1 elsewhere, so |1 - beta*k.k| <= 1.
    # Un-normalised keys blow the state up within a few dozen tokens.
    qn, qnorm = _l2norm(q)
    kn, knorm = _l2norm(k)
    q, k = qn, kn

    S = np.zeros((B, H, dk, dk), np.float32)
    states, outs = [], []
    for t in range(T):
        at, bt = alpha[:, t], beta[:, t]
        kt, vt = k[:, t], v[:, t]
        Y = S * at[:, :, :, None]
        s = (Y * kt[:, :, :, None]).sum(-2)
        S = Y - bt[:, :, None] * kt[:, :, :, None] * s[:, :, None, :] \
            + bt[:, :, None] * kt[:, :, :, None] * vt[:, :, None, :]
        states.append(S)
        outs.append((S * q[:, t][:, :, :, None]).sum(-2))

    o_cat = np.stack(outs, axis=1).reshape(B, T, H * dk)
    out = o_cat @ params[p + "o_w"] + params[p + "o_b"]
    cache = dict(q=q, k=k, v=v, alpha=alpha, beta=beta, states=states, o_cat=o_cat,
                 x=x, T=T, H=H, dk=dk, qnorm=qnorm, knorm=knorm)
    return out, cache


def kda_step(params, p, x_t, S, cfg):
    """Un solo token con el estado que ya había: o_t = q_tᵀ S_t.

    Es la misma función que `kda_forward`, sin el bucle: la atención recurrente
    guarda `S` y no necesita mirar atrás. Sin esto, generar obliga a repetir el
    prefijo entero en cada byte (O(T²)); con esto, cada byte cuesta O(1) y la
    memoria del estado no crece con el contexto.
    """
    B, T, D = x_t.shape
    H, dk = cfg["kda_heads"], cfg["kda_dim"]
    qkv = (x_t @ params[p + "qkv_w"] + params[p + "qkv_b"]).reshape(B, T, 3, H, dk)
    q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
    alpha = 1.0 / (1.0 + np.exp(-(x_t @ params[p + "a_w"] + params[p + "a_b"]))).reshape(B, T, H, dk)
    beta = 1.0 / (1.0 + np.exp(-(x_t @ params[p + "b_w"] + params[p + "b_b"]))).reshape(B, T, H, 1)
    q, _ = _l2norm(q)
    k, _ = _l2norm(k)

    S = S * alpha[:, -1, :, :, None]
    kn = k[:, -1]
    s_ = (S * kn[:, :, :, None]).sum(-2)
    bt = beta[:, -1, :, None]
    # Ojo: es k_i·(v_j − s_j), NO (v_i − s_j); por eso van los dos términos separados.
    S = S - bt * kn[:, :, :, None] * s_[:, :, None, :] \
        + bt * kn[:, :, :, None] * v[:, -1][:, :, None, :]
    o = (S * q[:, -1][:, :, :, None]).sum(-2).reshape(B, T, H * dk)
    out = o @ params[p + "o_w"] + params[p + "o_b"]
    return out, S


def kda_backward(params, p, c, dout):
    B, T, D = c["x"].shape
    H, dk = c["H"], c["dk"]
    g = {}
    d2 = dout.reshape(B * T, -1)
    g[p + "o_w"] = c["o_cat"].reshape(B * T, -1).T @ d2
    g[p + "o_b"] = d2.sum(0)
    dstack = (d2 @ params[p + "o_w"].T).reshape(B, T, H, dk)

    dq = np.zeros_like(c["q"])
    dk_ = np.zeros_like(c["k"])
    dv = np.zeros_like(c["v"])
    dalpha_pre = np.zeros_like(c["alpha"])
    dbeta_pre = np.zeros_like(c["beta"])
    dS_next = np.zeros_like(c["states"][0])
    zero = np.zeros_like(dS_next)

    for t in range(T - 1, -1, -1):
        S = c["states"][t]
        S_prev = c["states"][t - 1] if t > 0 else zero
        qt, kt, vt = c["q"][:, t], c["k"][:, t], c["v"][:, t]
        at, bt = c["alpha"][:, t], c["beta"][:, t]

        dO = dstack[:, t]
        dq[:, t] = (S * dO[:, :, None, :]).sum(-1)
        dS = dS_next + qt[:, :, :, None] * dO[:, :, None, :]

        Y = S_prev * at[:, :, :, None]
        s = (Y * kt[:, :, :, None]).sum(-2)

        # S = Y - beta k s^T + beta k v^T
        ds = -bt * (kt[:, :, :, None] * dS).sum(-2)
        kTdS = (kt[:, :, :, None] * dS).sum(-2)
        dk_[:, t] = (-bt * (dS * s[:, :, None, :]).sum(-1)
                     + bt * (dS * vt[:, :, None, :]).sum(-1))
        dv[:, t] = bt * kTdS
        dbeta_pre[:, t] = (-(kt[:, :, :, None] * dS * s[:, :, None, :]).sum((-1, -2))
                           + (kt[:, :, :, None] * dS * vt[:, :, None, :]).sum((-1, -2)))[..., None]

        # s = k^T Y
        dY = dS + kt[:, :, :, None] * ds[:, :, None, :]
        dk_[:, t] += (Y * ds[:, :, None, :]).sum(-1)

        # Y = Diag(alpha) S_prev
        dalpha_pre[:, t] = (dY * S_prev).sum(-1)
        dS_next = dY * at[:, :, :, None]

    dalpha = dalpha_pre * c["alpha"] * (1.0 - c["alpha"])
    dbeta = dbeta_pre * c["beta"] * (1.0 - c["beta"])
    x2 = c["x"].reshape(B * T, D)
    g[p + "a_w"] = x2.T @ dalpha.reshape(B * T, -1)
    g[p + "a_b"] = dalpha.reshape(B * T, -1).sum(0)
    g[p + "b_w"] = x2.T @ dbeta.reshape(B * T, H)
    g[p + "b_b"] = dbeta.reshape(B * T, H).sum(0)

    dq = _l2norm_backward(dq, c["q"], c["qnorm"])
    dk_ = _l2norm_backward(dk_, c["k"], c["knorm"])
    dqkv = np.stack([dq, dk_, dv], axis=2).reshape(B * T, 3 * H * dk)
    g[p + "qkv_w"] = x2.T @ dqkv
    g[p + "qkv_b"] = dqkv.sum(0)
    dx = dqkv @ params[p + "qkv_w"].T
    dx = dx + dalpha.reshape(B * T, -1) @ params[p + "a_w"].T
    dx = dx + dbeta.reshape(B * T, H) @ params[p + "b_w"].T
    return dx.reshape(B, T, D), g


# --------------------------------------------------------------------------- #
# Stable LatentMoE with SiTU-GLU
# --------------------------------------------------------------------------- #
def moe_forward(params, p, x, cfg):
    """x: (B,T,D) already normalised.  Shared expert + top-k latent experts."""
    B, T, D = x.shape
    x2 = x.reshape(-1, D)
    N, K = cfg["n_experts"], cfg["moe_topk"]

    z_s, c_s = situ_glu(x2, params[p + "sh_gate_w"], params[p + "sh_up_w"], params[p + "sh_out_w"])
    c_s["kind"] = "shared"

    lat = x2 @ params[p + "down_w"] + params[p + "down_b"]
    logits = x2 @ params[p + "router_w"]
    # DeepSeek V3, sin pérdida auxiliar: el sesgo solo decide QUIÉN entra en el
    # top-k; el peso de cada experto sale de los logits sin sesgo.
    bias = params.get(p + "route_bias")
    elegir = logits if bias is None else logits + bias
    part = np.argpartition(-elegir, K - 1, axis=-1)[:, :K]
    wsel = softmax(np.take_along_axis(logits, part, axis=-1))
    acc = np.zeros_like(lat)
    experts = []
    for e in range(N):
        hit = part == e
        tok = np.nonzero(hit.any(-1))[0]
        if tok.size == 0:
            experts.append(None)
            continue
        coef = (wsel * hit)[tok].sum(-1)
        y, ce = situ_glu(lat[tok], params[p + f"e{e}.gate_w"], params[p + f"e{e}.up_w"],
                         params[p + f"e{e}.out_w"])
        acc[tok] += coef[:, None] * y
        experts.append((tok, coef, ce, y))
    out = z_s + acc @ params[p + "up_w"] + params[p + "up_b"]
    carga = np.bincount(part.reshape(-1), minlength=N).astype(np.float32)
    cache = dict(x=x2, lat=lat, z_s=z_s, c_s=c_s, part=part, wsel=wsel, acc=acc,
                 experts=experts, cfg=cfg, carga=carga)
    return out.reshape(B, T, D), cache


def moe_backward(params, p, c, dz, g):
    cfg = c["cfg"]
    B, T, D = dz.shape
    dz2 = dz.reshape(-1, D)

    dx_s, gs = situ_glu_backward(dz2, c["c_s"])
    for kk, v in gs.items():
        g[p + "sh_" + kk] = v
    dx = dx_s

    g[p + "up_w"] = c["acc"].T @ dz2
    g[p + "up_b"] = dz2.sum(0)
    dacc = dz2 @ params[p + "up_w"].T

    dlat = np.zeros_like(c["lat"])
    dsel = np.zeros(c["part"].shape, np.float32)
    for e, ce in enumerate(c["experts"]):
        if ce is None:
            for kk in ("gate_w", "up_w", "out_w"):
                g[p + f"e{e}.{kk}"] = np.zeros_like(params[p + f"e{e}.{kk}"])
            continue
        tok, coef, cache, y = ce
        dcoef = (dacc[tok] * y).sum(-1)
        dy = coef[:, None] * dacc[tok]
        dxe, ge = situ_glu_backward(dy, cache)
        for kk, v in ge.items():
            g[p + f"e{e}.{kk}"] = v
        dlat[tok] += dxe
        dsel[tok] += dcoef[:, None] * (c["part"][tok] == e)

    dwsel = c["wsel"] * (dsel - (c["wsel"] * dsel).sum(-1, keepdims=True))
    dlogits = np.zeros((c["x"].shape[0], cfg["n_experts"]), np.float32)
    np.put_along_axis(dlogits, c["part"], dwsel, axis=-1)
    g[p + "router_w"] = c["x"].T @ dlogits
    dx = dx + dlogits @ params[p + "router_w"].T

    g[p + "down_w"] = c["x"].T @ dlat
    g[p + "down_b"] = dlat.sum(0)
    dx = dx + dlat @ params[p + "down_w"].T

    if p + "route_bias" in params:
        # No es un parámetro que aprenda el gradiente: gradiente cero (AdamW no lo
        # mueve, y al ser 1-D no le toca el weight decay) y se ajusta aquí, una vez
        # por paso de entrenamiento, hacia la carga media (DeepSeek V3, γ·sign).
        g[p + "route_bias"] = np.zeros_like(params[p + "route_bias"])
        gamma = cfg.get("moe_balance", 0.0)
        if gamma:
            carga = c["carga"]
            params[p + "route_bias"] += np.float32(gamma) * np.sign(carga.mean() - carga)
    return dx.reshape(B, T, D)


def desequilibrio(cache_moe) -> float:
    """Carga del experto más usado entre la media: 1.0 es reparto perfecto."""
    carga = cache_moe["carga"]
    return float(carga.max() / max(float(carga.mean()), 1e-9))
