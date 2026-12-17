import numpy as np
import pytest

from gravity import model
from gravity.tokenizer import decode, encode

TINY = {"vocab": 256, "ctx": 8, "d_model": 16, "d_ff": 32, "n_layer": 2, "n_head": 2}


def tiny_setup(seed=0):
    cfg = dict(TINY)
    params = model.init_params(cfg, seed)
    rng = np.random.default_rng(seed + 1)
    idx = rng.integers(0, 256, size=(2, cfg["ctx"]))
    tgt = rng.integers(0, 256, size=(2, cfg["ctx"]))
    return cfg, params, idx, tgt


def test_forward_shapes_and_loss_range():
    cfg, params, idx, tgt = tiny_setup()
    loss, logits, _ = model.forward(params, cfg, idx, tgt)
    assert logits.shape == (2 * cfg["ctx"], 256)
    assert 3.0 < float(loss) < 8.0  # ~ln(256)=5.55 at init


def _gradcheck(cfg, params, idx, tgt, h=1e-4, per_param=4, seed=7):
    """Worst relative error between analytic and central-difference gradients."""
    loss, grads = model.loss_and_grads(params, cfg, idx, tgt)
    rng = np.random.default_rng(seed)
    worst = 0.0
    checked = 0

    for name, arr in params.items():
        flat = arr.reshape(-1)

        for j in rng.choice(flat.size, size=min(per_param, flat.size), replace=False):
            old = flat[j]
            flat[j] = old + h
            lp = model.forward(params, cfg, idx, tgt)[0]
            flat[j] = old - h
            lm = model.forward(params, cfg, idx, tgt)[0]
            flat[j] = old
            num = (lp - lm) / (2 * h)
            ana = float(grads[name].reshape(-1)[j])
            worst = max(worst, abs(num - ana) / max(1e-3, abs(num), abs(ana)))
            checked += 1

    assert checked > 40
    return worst


def test_gradients_match_finite_differences():
    cfg, params, idx, tgt = tiny_setup()
    f64 = {k: v.astype(np.float64) for k, v in params.items()}
    assert _gradcheck(cfg, f64, idx, tgt) < 1e-4


def test_gradients_match_with_a_soft_mixture_of_experts():
    """With every expert active the router is differentiable end to end."""
    cfg = dict(TINY, moe=1, n_experts=4, moe_topk=4, d_latent=8, d_ff_expert=12, d_ff_shared=20)
    params = {k: v.astype(np.float64) for k, v in model.init_params(cfg, 0).items()}
    rng = np.random.default_rng(11)
    idx = rng.integers(0, 256, size=(2, cfg["ctx"]))
    tgt = rng.integers(0, 256, size=(2, cfg["ctx"]))
    assert _gradcheck(cfg, params, idx, tgt) < 1e-3


def test_moe_block_with_hard_top_k():
    """Top-k routing is piecewise constant, so check the block with routing away from ties."""
    cfg = dict(TINY, moe=1, n_experts=4, moe_topk=2, d_latent=8, d_ff_expert=12, d_ff_shared=20)
    params = {k: v.astype(np.float64) for k, v in model.init_params(cfg, 0).items()}

    for k in list(params):
        if k.endswith("gate_w"):
            params[k] = params[k] * 10.0

    rng = np.random.default_rng(0)
    h_in = rng.standard_normal((2, 4, cfg["d_model"]))
    R = rng.standard_normal((2, 4, cfg["d_model"]))

    def loss_of():
        z, _ = model.moe_mlp_forward(params, "l0.", h_in, cfg)
        return float((z * R).sum())

    _, cache = model.moe_mlp_forward(params, "l0.", h_in, cfg)
    grads = {}
    dx = model.moe_mlp_backward(params, "l0.", cfg, cache, R, grads)
    eps = 1e-5

    # input gradient
    for i, j, d in [(0, 0, 0), (1, 2, 5), (0, 3, 11)]:
        old = h_in[i, j, d]
        h_in[i, j, d] = old + eps
        lp = loss_of()
        h_in[i, j, d] = old - eps
        lm = loss_of()
        h_in[i, j, d] = old
        assert abs((lp - lm) / (2 * eps) - dx[i, j, d]) < 1e-4

    # parameter gradients, including the shared expert, the latent projections and one expert
    for name in ["l0.sh1_w", "l0.sh2_b", "l0.down_w", "l0.up_b", "l0.gate_w", "l0.e0.w1",
                 "l0.e3.w2"]:
        arr = params[name].reshape(-1)

        for j in range(min(2, arr.size)):
            old = arr[j]
            arr[j] = old + eps
            lp = loss_of()
            arr[j] = old - eps
            lm = loss_of()
            arr[j] = old
            assert abs((lp - lm) / (2 * eps) - float(grads[name].reshape(-1)[j])) < 1e-4, name


def test_every_parameter_gets_a_gradient_even_with_idle_experts():
    """8 experts, 1 token per position: most experts idle, but the optimiser needs all grads."""
    cfg = dict(TINY, moe=1, n_experts=8, moe_topk=1, d_latent=8, d_ff_expert=12, d_ff_shared=20)
    cfg["ctx"] = 2
    params = model.init_params(cfg, 0)
    idx = np.array([[65, 66]])
    tgt = np.array([[66, 67]])
    _, grads = model.loss_and_grads(params, cfg, idx, tgt)
    assert set(grads) == set(params)

    _, _, cache = model.forward(params, cfg, idx, tgt)
    routed = set(np.asarray(cache["layers"][0]["mlp"]["part"]).reshape(-1).tolist())
    assert 0 < len(routed) < 8

    for e in range(8):
        keys = [f"l0.e{e}.{p}" for p in ("w1", "b1", "w2", "b2")]

        if e in routed:
            assert any(np.any(grads[k] != 0) for k in keys), e
        else:
            assert all(np.all(grads[k] == 0) for k in keys), e


def test_top_k_router_uses_k_experts():
    cfg = dict(TINY, moe=1, n_experts=4, moe_topk=2, d_latent=8, d_ff_expert=12, d_ff_shared=20)
    params = model.init_params(cfg, 0)
    rng = np.random.default_rng(3)
    idx = rng.integers(0, 256, size=(1, cfg["ctx"]))
    _, _, cache = model.forward(params, cfg, idx)
    part = np.asarray(cache["layers"][0]["mlp"]["part"])
    assert part.shape == (cfg["ctx"], 2)
    assert all(len(set(row)) == 2 for row in part.tolist())


def test_attention_is_causal():
    cfg, params, idx, _ = tiny_setup()
    _, logits_a, _ = model.forward(params, cfg, idx)
    idx2 = idx.copy()
    idx2[:, cfg["ctx"] // 2 :] = (idx2[:, cfg["ctx"] // 2 :] + 17) % 256
    _, logits_b, _ = model.forward(params, cfg, idx2)
    half = cfg["ctx"] // 2
    a = logits_a.reshape(2, cfg["ctx"], -1)[:, :half]
    b = logits_b.reshape(2, cfg["ctx"], -1)[:, :half]
    assert np.allclose(a, b, atol=1e-6)


def test_ignored_targets_do_not_contribute():
    cfg, params, idx, tgt = tiny_setup()
    tgt2 = tgt.copy()
    tgt2[:, 3:] = -1
    loss, grads = model.loss_and_grads(params, cfg, idx, tgt2)
    loss_full, grads_full = model.loss_and_grads(params, cfg, idx, tgt)
    assert np.isfinite(loss)
    assert not np.allclose(grads["wte"], grads_full["wte"])


def test_sampling_is_deterministic_and_extends():
    cfg, params, idx, _ = tiny_setup()
    a = model.sample(params, cfg, idx[:1, :3], max_new_tokens=5, seed=3)
    b = model.sample(params, cfg, idx[:1, :3], max_new_tokens=5, seed=3)
    assert a.shape == (1, 8)
    assert np.array_equal(a, b)
    c = model.sample(params, cfg, idx[:1, :3], max_new_tokens=5, seed=4, temperature=0)
    assert np.array_equal(c[:, :3], idx[:1, :3])


def test_tokenizer_roundtrip():
    text = "Hola, ¿qué tal? 🐉 ñandú — 42\n"
    assert decode(encode(text)) == text


def test_init_is_reproducible():
    a = model.init_params(TINY, 5)
    b = model.init_params(TINY, 5)
    c = model.init_params(TINY, 6)
    assert all(np.array_equal(a[k], b[k]) for k in a)
    assert not np.array_equal(a["wte"], c["wte"])


def test_param_count_matches_init():
    assert model.n_params(TINY) == sum(v.size for v in model.init_params(TINY).values())
