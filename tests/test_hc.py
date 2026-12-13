"""mHC (DeepSeek V4): corrientes residuales y matrices doblemente estocásticas.

Se comprueba en float64 contra diferencias finitas, pieza por pieza y en el
modelo entero. Lo que NO se comprueba aquí es que mejore la calidad: con 2
capas no hay profundidad para que la restricción de Birkhoff signifique algo, y
eso solo se puede contestar entrenando.
"""

import numpy as np
import pytest

from gravity import hc, model

TINY = dict(
    model.DEFAULTS,
    arch="k3",
    hyper=2,
    hc_iters=3,
    d_model=16,
    n_layer=1,
    ctx=8,
    d_ff=32,
    kda_heads=2,
    kda_dim=8,
    d_latent=8,
    d_ff_expert=12,
    d_ff_shared=20,
    n_experts=4,
    moe_topk=2,
)


def _rel(num, ana):
    return abs(num - ana) / max(1e-6, abs(num), abs(ana))


def _check(arr, grad, loss_of, h=1e-6, per=5, seed=0):
    flat = arr.reshape(-1)
    rng = np.random.default_rng(seed)
    worst = 0.0
    for j in rng.choice(flat.size, size=min(per, flat.size), replace=False):
        old = flat[j]
        flat[j] = old + h
        lp = loss_of()
        flat[j] = old - h
        lm = loss_of()
        flat[j] = old
        worst = max(worst, _rel((lp - lm) / (2 * h), float(np.asarray(grad).reshape(-1)[j])))
    return worst


def test_sinkhorn_output_is_doubly_stochastic():
    rng = np.random.default_rng(0)
    logits = rng.standard_normal((4, 4)) * 2
    B, _ = hc.sinkhorn(logits, iters=12)
    assert np.allclose(B.sum(-1), 1.0, atol=1e-4)   # filas
    assert np.allclose(B.sum(-2), 1.0, atol=1e-9)   # columnas (la última pasada es por columnas)
    assert B.min() >= 0.0


def test_sinkhorn_gradient_matches_finite_differences():
    rng = np.random.default_rng(1)
    logits = rng.standard_normal((4, 4)) * 2
    weight = rng.standard_normal((4, 4))
    B, cache = hc.sinkhorn(logits, iters=6)
    dlogits = hc.sinkhorn_backward(weight, cache)
    loss_of = lambda: float((hc.sinkhorn(logits, iters=6)[0] * weight).sum())  # noqa: E731
    assert _check(logits, dlogits, loss_of) < 1e-6


def test_pre_mix_gradients():
    rng = np.random.default_rng(2)
    n, b, t, d = 3, 2, 4, 5
    H = rng.standard_normal((n, b, t, d))
    pre_w = rng.standard_normal(n)
    weight = rng.standard_normal((b, t, d))
    _, cache = hc.pre_forward(H, pre_w)
    dH, dpre = hc.pre_backward(weight, cache, n)
    loss_of = lambda: float((hc.pre_forward(H, pre_w)[0] * weight).sum())  # noqa: E731
    assert _check(H, dH, loss_of) < 1e-6
    assert _check(pre_w, dpre, loss_of) < 1e-6


def test_post_mix_gradients():
    rng = np.random.default_rng(3)
    n, b, t, d = 3, 2, 4, 5
    H = rng.standard_normal((n, b, t, d))
    y = rng.standard_normal((b, t, d))
    post_w = rng.standard_normal(n)
    B, _ = hc.sinkhorn(rng.standard_normal((n, n)), iters=4)
    weight = rng.standard_normal((n, b, t, d))
    _, cache = hc.post_forward(H, y, B, post_w)
    dH, dy, dB, dpost = hc.post_backward(weight, cache)
    loss_of = lambda: float((hc.post_forward(H, y, B, post_w)[0] * weight).sum())  # noqa: E731
    for name, arr, grad in (("H", H, dH), ("y", y, dy), ("B", B, dB), ("post_w", post_w, dpost)):
        assert _check(arr, grad, loss_of) < 1e-5, name


def test_full_model_with_mhc_matches_finite_differences():
    cfg = TINY
    params = {k: v.astype(np.float64) for k, v in model.init_params(cfg, 0).items()}
    rng = np.random.default_rng(4)
    for k in params:
        params[k] = params[k] + rng.standard_normal(params[k].shape) * 0.05
    idx = rng.integers(0, 256, size=(2, cfg["ctx"]))
    tgt = rng.integers(0, 256, size=(2, cfg["ctx"]))
    loss, grads = model.loss_and_grads(params, cfg, idx, tgt)
    assert 3.0 < float(loss) < 8.0
    assert set(grads) == set(params)
    loss_of = lambda: float(model.forward(params, cfg, idx, tgt)[0])  # noqa: E731
    worst = 0.0
    for name, arr in params.items():
        worst = max(worst, _check(arr, grads[name], loss_of, seed=5))
    assert worst < 1e-3, worst


def test_mhc_parameters_only_exist_when_asked_for():
    sin_hc = model.init_params(dict(TINY, hyper=0), 0)
    con_hc = model.init_params(TINY, 0)
    assert not any(k.endswith("mix_z") for k in sin_hc)
    n = TINY["hyper"]
    assert con_hc["l0.mix_z"].shape == (n, n)
    assert con_hc["l0.pre_w"].shape == (n,)
    assert model.n_params(TINY) > model.n_params(dict(TINY, hyper=0))


def test_mhc_save_load_roundtrip(tmp_path):
    from gravity import io

    params = model.init_params(TINY, 0)
    path = io.save(tmp_path / "hc.npz", params, TINY, meta={"name": "gravity"})
    back, cfg, _ = io.load(path)
    assert cfg["hyper"] == TINY["hyper"]
    idx = np.array([[65, 66, 67]])
    a = model.forward(params, TINY, idx)[1]
    b = model.forward(back, cfg, idx)[1]
    assert np.allclose(np.asarray(a), np.asarray(b), atol=0.2)


def test_default_model_has_no_mhc():
    """El modelo publicado sigue siendo el bloque de K3 sin corrientes extra."""
    cfg = dict(model.DEFAULTS, arch="k3", kda_heads=4, kda_dim=32,
               moe=1, n_experts=8, moe_topk=2, d_latent=48, d_ff_expert=48, d_ff_shared=128)
    assert not cfg.get("hyper")
    assert not any(k.endswith("mix_z") for k in model.init_params(cfg, 0))


@pytest.mark.parametrize("steps", [2])
def test_mhc_trains_without_nan(steps):
    from gravity.optim import AdamW

    cfg = dict(TINY, ctx=16)
    params = model.init_params(cfg, 0)
    opt = AdamW(params, lr=1e-3)
    rng = np.random.default_rng(6)
    for _ in range(steps):
        idx = rng.integers(0, 256, size=(2, cfg["ctx"]))
        tgt = rng.integers(0, 256, size=(2, cfg["ctx"]))
        loss, grads = model.loss_and_grads(params, cfg, idx, tgt)
        assert np.isfinite(float(loss))
        opt.step(params, grads)
