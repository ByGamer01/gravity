import json
from pathlib import Path

import numpy as np
import pytest

from gravity import model
from gravity.io import describe, load, quantize, resolve_weights, save, size_report
from gravity.tokenizer import decode, encode

TINY = {"vocab": 256, "ctx": 16, "d_model": 16, "d_ff": 32, "n_layer": 1, "n_head": 2}


def test_roundtrip_keeps_everything(tmp_path):
    params = model.init_params(TINY, 3)
    cfg = dict(TINY)
    path = save(tmp_path / "m.npz", params, cfg, meta={"name": "test"})
    back, cfg2, meta = load(path)
    assert cfg2 == cfg
    assert meta["name"] == "test"
    assert set(back) == set(params)

    for k in params:
        assert back[k].shape == params[k].shape
        assert back[k].dtype == np.float32


def test_quantization_error_is_bounded(tmp_path):
    params = model.init_params(TINY, 4)
    quant = quantize(params)

    for name, arr in params.items():
        if name + "__scale" not in quant:
            assert np.allclose(quant[name], arr)
            continue

        scale = float(quant[name + "__scale"])
        err = np.abs(arr - quant[name].astype(np.float32) * scale).max()
        assert quant[name].dtype == np.int8
        assert err <= scale  # half a step of rounding, at worst


def test_weights_are_smaller_than_float32(tmp_path):
    params = model.init_params({**TINY, "d_model": 64, "d_ff": 128}, 0)
    q = save(tmp_path / "q.npz", params, {**TINY, "d_model": 64, "d_ff": 128})
    f = save(tmp_path / "f.npz", params, {**TINY, "d_model": 64, "d_ff": 128},
             quantize_weights=False)
    assert q.stat().st_size < f.stat().st_size


def test_load_rejects_missing_parameters(tmp_path):
    params = model.init_params(TINY, 0)
    broken = {k: v for k, v in params.items() if k != "lnf_g"}
    path = tmp_path / "broken.npz"
    np.savez_compressed(path, **quantize(broken), __meta__=np.array(json.dumps({"cfg": TINY})))

    with pytest.raises(ValueError, match="lacks parameters"):
        load(path)


def test_describe_and_size_report(tmp_path):
    params = model.init_params(TINY, 0)
    path = save(tmp_path / "m.npz", params, dict(TINY))
    assert "params=" in describe(dict(TINY))
    assert size_report(path)["file_bytes"] > 0


def test_info_reads_only_the_meta(tmp_path, capsys, monkeypatch):
    from gravity import __main__ as cli
    from gravity import io as gio

    path = save(tmp_path / "m.npz", model.init_params(TINY, 0), dict(TINY), meta={"name": "t"})
    monkeypatch.setattr(gio, "load", lambda *a, **k: pytest.fail("info loaded the weights"))
    assert cli.info(["--weights", str(path)]) == 0
    out = capsys.readouterr().out
    assert describe(dict(TINY)) in out and "name: t" in out


def test_saved_text_still_decodes(tmp_path):
    params = model.init_params(TINY, 0)
    path = save(tmp_path / "m.npz", params, dict(TINY))
    back, cfg, _ = load(path)
    assert decode(encode("ñ")) == "ñ"
    assert cfg["ctx"] == TINY["ctx"]


def test_resolve_weights_prefers_an_explicit_path(tmp_path):
    explicit = tmp_path / "m.npz"
    explicit.write_bytes(b"x")
    assert resolve_weights(str(explicit)) == explicit


def test_resolve_weights_falls_back_to_the_checkout():
    path = resolve_weights()
    assert path.name == "gravity.npz"
    assert path.exists()


def test_resolve_weights_honours_the_environment(monkeypatch, tmp_path):
    target = tmp_path / "env.npz"
    target.write_bytes(b"x")
    monkeypatch.setenv("GRAVITY_WEIGHTS", str(target))
    assert resolve_weights() == target


def test_resolve_weights_explains_itself_when_nothing_is_found(monkeypatch, tmp_path):
    monkeypatch.delenv("GRAVITY_WEIGHTS", raising=False)
    monkeypatch.chdir(tmp_path)
    import gravity.io as io

    monkeypatch.setattr(io, "__file__", str(tmp_path / "nope" / "io.py"))

    with pytest.raises(SystemExit, match="no encuentro los pesos"):
        resolve_weights()

def test_save_is_atomic_and_leaves_no_temporary_file(tmp_path):
    """The automatic loop saves while another session may be loading: no partial files."""
    ruta = tmp_path / "m.npz"
    save(ruta, model.init_params(TINY, 1), dict(TINY), meta={"name": "uno"})
    save(ruta, model.init_params(TINY, 2), dict(TINY), meta={"name": "dos"})
    _, _, meta = load(ruta)
    assert meta["name"] == "dos"
    assert [p.name for p in tmp_path.iterdir()] == ["m.npz"]


def test_real_float_config_value_survives_save(tmp_path):
    from gravity import io, model

    cfg = dict(model.DEFAULTS, d_model=16, n_layer=1, ctx=8, d_ff=32, n_head=2,
               moe=1, n_experts=4, moe_topk=2, d_latent=8, d_ff_expert=12, d_ff_shared=20,
               arch="k3", kda_heads=2, kda_dim=8, moe_balance=0.01)
    ruta = io.save(tmp_path / "b.npz", model.init_params(cfg, 0), cfg)
    params, cargado, _ = io.load(ruta)
    assert cargado["moe_balance"] == 0.01 and cargado["d_model"] == 16
    assert "l0.route_bias" in params
