"""El entrenador de PyTorch calcula lo mismo que el de NumPy (que está verificado
con diferencias finitas): misma pérdida, mismos gradientes, mismo equilibrado."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from gravity import model, torch_train as tt  # noqa: E402

CFG = dict(model.DEFAULTS, arch="k3", d_model=16, n_layer=2, ctx=40, kda_heads=2, kda_dim=8,
           d_latent=8, d_ff_expert=12, d_ff_shared=20, n_experts=4, moe_topk=2, moe=1,
           moe_balance=0.01)


def _datos(seed=0):
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 256, size=(3, CFG["ctx"]))
    return x, np.roll(x, -1, axis=1)


@pytest.mark.parametrize("chunk,olvido", [(16, 0.0), (4, 0.0), (3, 0.0), (4, -15.0), (32, 0.0), (32, -15.0)])
def test_misma_perdida_y_gradientes(chunk, olvido):
    """Bloques: uno con relleno, varios justos, varios con relleno; y α ≈ e⁻¹⁵,
    que el modelo entrenado usa de verdad en parte de sus canales."""
    params = {k: v.astype(np.float64) for k, v in model.init_params(CFG, seed=1).items()}
    for i in range(CFG["n_layer"]):
        params[f"l{i}.a_b"] += olvido
    x, y = _datos()
    p = tt.a_torch(params, "cpu", torch.float64)
    loss_t, _, cargas = tt.forward(p, CFG, torch.as_tensor(x), torch.as_tensor(y), chunk=chunk)
    loss_t.backward()

    copia = {k: v.copy() for k, v in params.items()}
    loss_n, grads = model.loss_and_grads(copia, CFG, x, y)  # mueve route_bias en el sitio

    assert loss_t.item() == pytest.approx(loss_n, rel=1e-10)
    for name, g in grads.items():
        if name.endswith("route_bias"):
            continue
        np.testing.assert_allclose(p[name].grad.numpy(), g, rtol=1e-7, atol=1e-8, err_msg=name)

    tt.equilibrar(p, CFG, cargas)
    for i in range(CFG["n_layer"]):
        k = f"l{i}.route_bias"
        np.testing.assert_allclose(p[k].numpy(), copia[k], err_msg=k)


def test_unos_pasos_bajan_la_perdida_y_se_guarda_para_numpy(tmp_path):
    texto = tmp_path / "t.txt"
    texto.write_text("hola mundo, esto es Gravity. " * 400, encoding="utf-8")
    out = tmp_path / "m.npz"
    tt.main(["--data", str(texto), "--out", str(out), "--steps", "40", "--batch", "4",
             "--ctx", "16", "--d-model", "16", "--n-layer", "1", "--kda-heads", "2",
             "--kda-dim", "8", "--moe-experts", "4", "--d-latent", "8", "--d-ff-expert", "8",
             "--d-ff-shared", "16", "--lr", "0.01", "--warmup", "5", "--log-every", "10",
             "--eval-every", "40", "--device", "cpu"])
    from gravity.io import load

    params, cfg, meta = load(out)
    assert meta["trainer"] == "torch" and meta["val_bpb"] < 6.0
    ids = np.array([[ord(c) for c in "hola "]])
    assert model.sample(params, cfg, ids, 5, seed=0).shape == (1, 10)


@pytest.mark.parametrize("C,s", [(8, 4), (64, 16), (12, 4), (16, 16)])
def test_decaimientos_por_sub_bloques_igual_que_por_pares(C, s):
    """Partir el decaimiento en la frontera da lo mismo que calcularlo por pares,
    también con log α de hasta −22 por paso (como en el modelo entrenado)."""
    g = torch.Generator().manual_seed(0)
    kk = torch.randn(2, 3, 2, C, 8, generator=g, dtype=torch.float64)
    q = torch.randn(2, 3, 2, C, 8, generator=g, dtype=torch.float64)
    L = (-torch.rand(2, 3, 2, C, 8, generator=g, dtype=torch.float64) * 22).cumsum(-2)
    E = torch.exp((L[..., :, None, :] - L[..., None, :, :]).clamp(max=0))
    unos = torch.ones(C, C, dtype=torch.bool)
    A_ref = torch.einsum("...ri,...ji,...rji->...rj", kk, kk, E) * unos.tril(-1)
    P_ref = torch.einsum("...ri,...ji,...rji->...rj", q, kk, E) * unos.tril()
    A, P = tt.decaimientos(kk, q, L, s)
    torch.testing.assert_close(A, A_ref, rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(P, P_ref, rtol=1e-10, atol=1e-12)


def test_sin_posiciones_no_entrena_wpe(tmp_path):
    texto = tmp_path / "t.txt"
    texto.write_text("hola mundo, esto es Gravity. " * 200, encoding="utf-8")
    out = tmp_path / "m.npz"
    tt.main(["--data", str(texto), "--out", str(out), "--steps", "5", "--batch", "2", "--ctx", "16",
             "--d-model", "16", "--n-layer", "1", "--kda-heads", "2", "--kda-dim", "8",
             "--moe-experts", "4", "--d-latent", "8", "--d-ff-expert", "8", "--d-ff-shared", "16",
             "--eval-every", "5", "--log-every", "5", "--device", "cpu", "--nope"])
    from gravity.io import load

    params, cfg, _ = load(out)
    assert cfg["nope"] and not params["wpe"].any()
