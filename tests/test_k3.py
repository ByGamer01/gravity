"""Kimi-K3 block: KDA, SiTU-GLU, latent MoE, and the whole model.

Every analytic gradient here is compared against central differences in
float64.  The tolerance is relative with an absolute floor, because several
routed-expert gradients are legitimately near zero.
"""

import numpy as np
import pytest

from gravity import io, k3, model

TINY_K3 = dict(
    model.DEFAULTS,
    arch="k3",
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
    moe=1,
)


def _f64(cfg, seed=0):
    return {k: v.astype(np.float64) for k, v in model.init_params(cfg, seed).items()}


def _rel(num, ana):
    return abs(num - ana) / max(1e-6, abs(num), abs(ana))


def _check(name, arr, grad, loss_of, h=1e-6, per_param=4, seed=7):
    """Worst relative error over a few coordinates of one parameter."""
    flat = arr.reshape(-1)
    rng = np.random.default_rng(seed)
    worst = 0.0

    for j in rng.choice(flat.size, size=min(per_param, flat.size), replace=False):
        old = flat[j]
        flat[j] = old + h
        lp = loss_of()
        flat[j] = old - h
        lm = loss_of()
        flat[j] = old
        worst = max(worst, _rel((lp - lm) / (2 * h), float(np.asarray(grad).reshape(-1)[j])))

    return worst


# --------------------------------------------------------------------------- #
# pieces
# --------------------------------------------------------------------------- #
def test_rmsnorm_matches_finite_differences():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((3, 5, 8))
    g = rng.standard_normal(8)
    dy = rng.standard_normal((3, 5, 8))
    _, cache = k3.rmsnorm(x, g)
    dx, dg = k3.rmsnorm_backward(dy, cache)
    loss_of = lambda: float((k3.rmsnorm(x, g)[0] * dy).sum())  # noqa: E731
    assert _check("x", x, dx, loss_of) < 1e-6
    assert _check("g", g, dg, loss_of) < 1e-6


def test_situ_glu_is_bounded_where_gelu_would_blow_up():
    """|act| <= beta1 * beta2 however large the input gets: that is the point."""
    # x is far outside tanh's linear zone
    rng = np.random.default_rng(0)
    x = rng.standard_normal((3, 5)) * 50.0
    wg, wu, wo = (rng.standard_normal((5, 4)) * 10.0, rng.standard_normal((5, 4)) * 10.0,
                  rng.standard_normal((4, 6)))
    _, cache = k3.situ_glu(x, wg, wu, wo)
    assert np.abs(cache["act"]).max() <= float(k3.BETA1) * float(k3.BETA2) + 1e-3
    assert np.abs(cache["gate"]).max() <= float(k3.BETA1) + 1e-3
    assert np.abs(cache["up"]).max() <= float(k3.BETA2) + 1e-3


def test_situ_glu_gradients_match_finite_differences():
    """Checked in the unsaturated regime: at saturation the slope is zero and
    central differences of a flat function are pure noise."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((3, 5)) * 0.5
    wg, wu, wo = (rng.standard_normal((5, 4)) * 0.3, rng.standard_normal((5, 4)) * 0.3,
                  rng.standard_normal((4, 6)) * 0.3)
    _, cache = k3.situ_glu(x, wg, wu, wo)
    dy = rng.standard_normal((3, 6))
    dx, g = k3.situ_glu_backward(dy, cache)
    loss_of = lambda: float((k3.situ_glu(x, wg, wu, wo)[0] * dy).sum())  # noqa: E731

    for name, arr, grad in (("x", x, dx), ("gate", wg, g["gate_w"]),
                            ("up", wu, g["up_w"]), ("out", wo, g["out_w"])):
        assert _check(name, arr, grad, loss_of) < 1e-6, name


def test_kda_is_causal():
    """Token t cannot see tokens after it: perturb the tail, keep the head."""
    cfg = TINY_K3
    params = _f64(cfg)
    rng = np.random.default_rng(1)
    x = rng.standard_normal((1, cfg["ctx"], cfg["d_model"]))
    o1, _ = k3.kda_forward(params, "l0.", x, cfg)
    x2 = x.copy()
    x2[:, 4:] += 1.0
    o2, _ = k3.kda_forward(params, "l0.", x2, cfg)
    assert np.allclose(o1[:, :4], o2[:, :4])
    assert not np.allclose(o1[:, 4:], o2[:, 4:])


def test_kda_constant_state_keeps_memory_of_the_past():
    """The state does not grow with context: it is a fixed dk x dk matrix."""
    cfg = TINY_K3
    params = _f64(cfg)
    rng = np.random.default_rng(2)
    x = rng.standard_normal((1, 6, cfg["d_model"]))
    _, cache = k3.kda_forward(params, "l0.", x, cfg)
    assert cache["states"][0].shape == (1, cfg["kda_heads"], cfg["kda_dim"], cfg["kda_dim"])


def test_kda_gradients_match_finite_differences():
    cfg = TINY_K3
    params = _f64(cfg)
    rng = np.random.default_rng(3)
    x = rng.standard_normal((2, 6, cfg["d_model"])) * 0.5

    for name in ("qkv_w", "qkv_b", "a_w", "a_b", "b_w", "b_b", "o_w", "o_b"):
        params["l0." + name] += rng.standard_normal(params["l0." + name].shape) * 0.1

    dy = rng.standard_normal((2, 6, cfg["d_model"])) * 0.1
    _, cache = k3.kda_forward(params, "l0.", x, cfg)
    dx, g = k3.kda_backward(params, "l0.", cache, dy)
    loss_of = lambda: float((k3.kda_forward(params, "l0.", x, cfg)[0] * dy).sum())  # noqa: E731
    assert _check("dx", x, dx, loss_of) < 1e-6

    for name in ("qkv_w", "qkv_b", "a_w", "a_b", "b_w", "b_b", "o_w", "o_b"):
        err = _check(name, params["l0." + name], g["l0." + name], loss_of)
        assert err < 1e-5, (name, err)


def test_moe_shared_and_routed_gradients_match_finite_differences():
    cfg = TINY_K3
    params = _f64(cfg)
    rng = np.random.default_rng(4)
    x = rng.standard_normal((2, 5, cfg["d_model"])) * 0.5

    for name in list(params):
        if (name.startswith("l0.")
                and any(t in name
                        for t in ("e0", "e1", "e2", "e3", "sh_", "down", "up_", "router"))):
            params[name] += rng.standard_normal(params[name].shape) * 0.1

    dy = rng.standard_normal((2, 5, cfg["d_model"])) * 0.1
    _, cache = k3.moe_forward(params, "l0.", x, cfg)
    grads = {}
    dx = k3.moe_backward(params, "l0.", cache, dy, grads)
    loss_of = lambda: float((k3.moe_forward(params, "l0.", x, cfg)[0] * dy).sum())  # noqa: E731
    assert _check("dx", x, dx, loss_of) < 1e-6

    for name in ("l0.sh_gate_w", "l0.sh_out_w", "l0.down_w", "l0.up_w",
                 "l0.router_w", "l0.e0.gate_w", "l0.e0.up_w", "l0.e0.out_w"):
        err = _check(name, params[name], grads[name], loss_of)
        assert err < 1e-4, (name, err)


# --------------------------------------------------------------------------- #
# whole model
# --------------------------------------------------------------------------- #
def test_k3_full_model_gradients_match_finite_differences():
    cfg = TINY_K3
    params = _f64(cfg)
    rng = np.random.default_rng(5)

    for k in params:
        params[k] += rng.standard_normal(params[k].shape) * 0.05

    idx = rng.integers(0, 256, size=(2, cfg["ctx"]))
    tgt = rng.integers(0, 256, size=(2, cfg["ctx"]))
    loss, grads = model.loss_and_grads(params, cfg, idx, tgt)
    assert 3.0 < float(loss) < 8.0
    assert set(grads) == set(params)
    loss_of = lambda: float(model.forward(params, cfg, idx, tgt)[0])  # noqa: E731
    worst = 0.0

    for name, arr in params.items():
        worst = max(worst, _check(name, arr, grads[name], loss_of, seed=11))

    assert worst < 2e-4, worst


def test_k3_extra_parameters_over_gpt_block():
    """K3 pays for KDA (a_w/b_w, no kv cache) and the router; count it, do not guess."""
    gpt = dict(model.DEFAULTS, d_model=64, n_layer=2, ctx=64, d_ff=256, n_head=4)
    k3cfg = dict(gpt, arch="k3", kda_heads=2, kda_dim=32, moe=1, n_experts=8,
                 moe_topk=2, d_latent=24, d_ff_expert=48, d_ff_shared=128)
    assert model.n_params(k3cfg) > model.n_params(gpt)


def test_k3_parameters_cover_all_blocks():
    """Every block allocates the KDA and MoE tensors; no silent shared weights."""
    cfg = dict(TINY_K3, n_layer=2)
    params = model.init_params(cfg, 0)

    for i in range(2):
        for suffix in ("qkv_w", "a_w", "b_w", "o_w", "router_w", "down_w", "up_w",
                       "ln1_g", "ln2_g"):
            assert f"l{i}.{suffix}" in params, suffix

        assert "ln1_b" not in params  # RMSNorm has a gain only

    assert "lnf_b" not in params


def test_k3_save_load_roundtrip(tmp_path):
    cfg = dict(TINY_K3, n_layer=2)
    params = model.init_params(cfg, 3)
    path = io.save(tmp_path / "k3.npz", params, cfg, meta={"name": "test"})
    back, cfg2, meta = io.load(path)
    assert cfg2["arch"] == "k3"
    assert set(back) == set(params)
    idx = np.array([[65, 66, 67, 68]])
    a = model.forward(params, cfg, idx)[1]
    b = model.forward(back, cfg2, idx)[1]
    assert np.allclose(np.asarray(a), np.asarray(b), atol=0.2)


def test_k3_forward_is_deterministic():
    cfg = TINY_K3
    params = model.init_params(cfg, 0)
    idx = np.array([[1, 2, 3, 4]])
    assert np.allclose(model.forward(params, cfg, idx)[1],
                       model.forward(params, cfg, idx)[1])


@pytest.mark.parametrize("steps", [3])
def test_k3_trains_without_nan(steps):
    """A few AdamW steps in float32: the loss must not explode or go NaN."""
    cfg = dict(TINY_K3, ctx=16)
    params = model.init_params(cfg, 0)
    from gravity.optim import AdamW

    opt = AdamW(params, lr=1e-3, weight_decay=0.01)
    rng = np.random.default_rng(6)
    losses = []

    for _ in range(steps):
        idx = rng.integers(0, 256, size=(2, cfg["ctx"]))
        tgt = rng.integers(0, 256, size=(2, cfg["ctx"]))
        loss, grads = model.loss_and_grads(params, cfg, idx, tgt)
        losses.append(float(loss))
        opt.step(params, grads)

    assert all(np.isfinite(l) for l in losses)
    assert losses[-1] < 9.0


def test_kda_step_matches_the_loop_exactly():
    """The O(1)-per-token path must match running over the whole prefix."""
    from gravity import k3

    cfg = dict(TINY_K3, n_layer=2)
    params = _f64(cfg)
    rng = np.random.default_rng(9)
    x = rng.standard_normal((1, 6, cfg["d_model"]))
    out, cache = k3.kda_forward(params, "l0.", x, cfg)
    S = np.zeros_like(cache["states"][0])
    o = None

    for t in range(x.shape[1]):
        o, S = k3.kda_step(params, "l0.", x[:, t : t + 1], S, cfg)

    assert np.allclose(S, cache["states"][-1], atol=0)
    assert np.allclose(o, out[:, -1:], atol=0)


def test_forward_step_matches_the_full_prefix():
    cfg = dict(TINY_K3, n_layer=2)
    params = model.init_params(cfg, 0)
    ids = np.array([[65, 66, 67, 68, 69]])
    completo = model.logits_last(params, cfg, ids)
    state = model.init_state(cfg, batch=1)
    last = None

    for i in ids[0]:
        last = model.forward_step(params, cfg, np.array([i]), state)

    assert np.allclose(completo, last, atol=1e-6)
    # the state does not grow with context: always dk x dk per head
    assert state["S"][0].shape == (1, cfg["kda_heads"], cfg["kda_dim"], cfg["kda_dim"])


def test_forward_without_keep_scores_the_same_with_far_less_memory():
    import tracemalloc

    cfg = dict(TINY_K3, n_layer=4, ctx=64, kda_heads=4, kda_dim=16)
    params = model.init_params(cfg, 0)
    x = np.random.default_rng(0).integers(0, 256, (1, cfg["ctx"]))
    y = np.roll(x, -1, axis=1)

    def medir(keep):
        tracemalloc.start()
        loss, logits, _ = model.forward(params, cfg, x, y, keep=keep)
        pico = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        return loss, logits, pico

    loss, logits, pico = medir(True)
    loss2, logits2, pico2 = medir(False)
    assert loss2 == loss and np.array_equal(logits2, logits)
    assert pico2 < pico / 3  # keep=True holds every layer's per-step KDA states


def test_aporta_keeps_no_cache_and_gives_the_same_bits(tmp_path, monkeypatch):
    """«¿lo sé?» on a k3 checkpoint loaded as the chat loads it: the same bits as before."""
    from io import StringIO

    from gravity import repl
    from gravity.tokenizer import encode

    cfg = dict(TINY_K3, n_layer=2, ctx=32)
    base = io.save(tmp_path / "k3.npz", model.init_params(cfg, 0), cfg, meta={"name": "gravity"})
    s = repl.Sesion(base, out=StringIO(), color=False, stats=False, auto=False)
    prompt = [int(i) for i in encode(f"{repl.USER_MARK} ¿qué hace ls?\n{repl.BOT_MARK} ")]
    nuevo = s._aporta(prompt, "lista todo")
    pedido = []
    completo = model.forward

    def antes(*args, keep=True):
        """The training forward with every cache, as _aporta used it before."""
        pedido.append(keep)
        return completo(*args)

    monkeypatch.setattr(model, "forward", antes)
    assert s._aporta(prompt, "lista todo") == nuevo
    assert pedido == [False, False]


def test_stateful_generation_is_faster_than_repeating_the_prefix():
    """Not a wall-clock benchmark: checks that the cheap path does not recompute the prefix."""
    import time

    cfg = dict(TINY_K3, n_layer=2, ctx=32)
    params = model.init_params(cfg, 0)
    prompt = list(b"En un lugar de la Mancha")
    t0 = time.time()

    list(model.sample_stream(params, cfg, np.array([prompt]), max_new_tokens=24, seed=1))
    rapido = time.time() - t0

    def lento():
        ids = list(prompt)

        for _ in range(24):
            last = model.logits_last(params, cfg, np.array([ids[-cfg["ctx"]:]]))
            ids.append(int(model.next_token(last, 0.8, None, np.random.default_rng(1))[0]))

        return ids

    t0 = time.time()
    lento()
    lento_s = time.time() - t0
    assert rapido < lento_s


def test_nope_order_comes_from_kda_and_wpe_is_unused():
    cfg = dict(TINY_K3, nope=1)
    params = model.init_params(cfg, 0)
    x = np.random.default_rng(0).integers(0, 256, (2, cfg["ctx"]))
    y = np.roll(x, -1, axis=1)
    _, grads = model.loss_and_grads(params, cfg, x, y)
    assert not params["wpe"].any() and not grads["wpe"].any()   # neither used nor trained
    # without positions it still tells order apart: "ab" differs from "ba"
    uno = model.logits_last(params, cfg, np.array([[97, 98]]))
    otro = model.logits_last(params, cfg, np.array([[98, 97]]))
    assert not np.allclose(uno, otro)


# --------------------------------------------------------------------------- #
# DeepSeek V3: auxiliary-loss-free load balancing
# --------------------------------------------------------------------------- #
BAL = dict(TINY_K3, moe_balance=0.01)


def test_bias_selects_but_does_not_weight():
    # the bias forces expert 0 and vetoes expert 3
    params = _f64(BAL)
    rng = np.random.default_rng(3)
    x = rng.standard_normal((2, 5, BAL["d_model"])) * 0.5
    params["l0.route_bias"][:] = [100.0, 0.0, 0.0, -100.0]
    _, cache = k3.moe_forward(params, "l0.", x, BAL)
    assert (cache["part"] == 0).any(-1).all() and not (cache["part"] == 3).any()
    logits = cache["x"] @ params["l0.router_w"]
    sin_sesgo = model.softmax(np.take_along_axis(logits, cache["part"], axis=-1))
    np.testing.assert_allclose(cache["wsel"], sin_sesgo)


def test_bias_rises_for_underloaded_experts():
    params = _f64(BAL)
    rng = np.random.default_rng(3)
    x = rng.standard_normal((2, 5, BAL["d_model"])) * 0.5
    _, cache = k3.moe_forward(params, "l0.", x, BAL)
    grads = {}
    k3.moe_backward(params, "l0.", cache, np.zeros_like(x), grads)
    carga = cache["carga"]
    esperado = 0.01 * np.sign(carga.mean() - carga)
    np.testing.assert_allclose(params["l0.route_bias"], esperado)
    assert not grads["l0.route_bias"].any()  # AdamW does not touch it


def test_gradients_stay_exact_with_balancing():
    params = _f64(BAL)
    rng = np.random.default_rng(5)

    for k in params:
        params[k] += rng.standard_normal(params[k].shape) * 0.05

    idx = rng.integers(0, 256, size=(2, BAL["ctx"]))
    tgt = rng.integers(0, 256, size=(2, BAL["ctx"]))
    loss, grads = model.loss_and_grads(params, BAL, idx, tgt)
    assert set(grads) == set(params)
    loss_of = lambda: float(model.forward(params, BAL, idx, tgt)[0])  # noqa: E731
    worst = max(_check(n, a, grads[n], loss_of, seed=11) for n, a in params.items())
    assert worst < 2e-4, worst


def test_old_weights_without_bias_route_the_same():
    params = _f64(TINY_K3)
    assert "l0.route_bias" not in params
    # γ in cfg but no bias: nothing changes
    x = np.random.default_rng(1).standard_normal((1, 4, TINY_K3["d_model"]))
    a, _ = k3.moe_forward(params, "l0.", x, BAL)
    b, _ = k3.moe_forward(params, "l0.", x, TINY_K3)
    np.testing.assert_array_equal(a, b)


def test_resuming_old_checkpoint_adds_balancing(tmp_path):
    from gravity import train

    (tmp_path / "datos").mkdir()
    (tmp_path / "datos" / "t.txt").write_text("En un lugar de la Mancha. " * 400, "utf-8")
    viejo = tmp_path / "viejo.npz"
    comun = ["--data", str(tmp_path / "datos"), "--steps", "3", "--batch", "2", "--ctx", "16",
             "--d-model", "16", "--n-layer", "1", "--n-head", "2", "--kda-heads", "2",
             "--kda-dim", "8", "--log-every", "1", "--eval-every", "3", "--val-bytes", "512"]
    train.main(comun + ["--out", str(viejo), "--moe-balance", "0"])
    params, cfg, _ = io.load(viejo)
    assert "l0.route_bias" not in params and not cfg.get("moe_balance")

    nuevo = tmp_path / "nuevo.npz"
    train.main(comun + ["--out", str(nuevo), "--resume", str(viejo), "--moe-balance", "0.01"])
    params, cfg, _ = io.load(nuevo)
    assert cfg["moe_balance"] == 0.01
    assert params["l0.route_bias"].any()  # started at zero and has already moved
