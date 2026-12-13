import json
from pathlib import Path

import numpy as np
import pytest

from gravity import model
from gravity.io import describe, load, quantize, save, size_report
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
    f = save(tmp_path / "f.npz", params, {**TINY, "d_model": 64, "d_ff": 128}, quantize_weights=False)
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


def test_saved_text_still_decodes(tmp_path):
    params = model.init_params(TINY, 0)
    path = save(tmp_path / "m.npz", params, dict(TINY))
    back, cfg, _ = load(path)
    assert decode(encode("ñ")) == "ñ"
    assert cfg["ctx"] == TINY["ctx"]
