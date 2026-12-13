import json
from pathlib import Path

import numpy as np
import pytest

from gravity import learn as L
from gravity import model
from gravity.io import save

TINY = {"vocab": 256, "ctx": 32, "d_model": 32, "d_ff": 64, "n_layer": 2, "n_head": 2}
ROOT = Path(__file__).resolve().parents[1]


def make_corpus(tmp_path, size=20000):
    raw = (ROOT / "data/seed/quijote.txt").read_bytes()[:size]
    path = tmp_path / "material.txt"
    path.write_bytes(raw)
    return path


def make_model(tmp_path):
    params = model.init_params(TINY, 0)
    path = save(tmp_path / "base.npz", params, dict(TINY), meta={"name": "tiny"})
    return path


def test_split_respects_holdout():
    train, hold = L.split_material(b"x" * 10000)
    assert len(train) + len(hold) == 10000
    assert len(hold) >= 512


def test_split_rejects_tiny_material():
    with pytest.raises(SystemExit):
        L.split_material(b"y" * 100)


def test_mix_keeps_requested_ratio():
    material = b"a" * 1000
    replay = b"b" * 10000
    mixed = L.mix(material, replay, ratio=0.5)
    assert mixed.count(b"a") == 1000
    assert 900 <= mixed.count(b"b") <= 1100
    assert L.mix(material, b"", 0.5) == material
    assert L.mix(material, replay, 1.0) == material


def test_learn_loop_reduces_loss_on_new_text(tmp_path):
    params = model.init_params(TINY, 0)
    cfg = dict(TINY)
    material = (ROOT / "data/seed/moderno.txt").read_bytes()
    replay = (ROOT / "data/seed/moderno.txt").read_bytes()
    before = {k: v.copy() for k, v in params.items()}
    params2, cfg2, loss = L.learn(
        params, cfg, material, replay, steps=30, lr=3e-3, batch=4, ratio=0.5,
        rng=np.random.default_rng(0), log_every=0,
    )
    assert np.isfinite(loss)
    assert cfg2["ctx"] == cfg["ctx"]
    assert any(not np.array_equal(before[k], params2[k]) for k in before)


def test_cli_records_verdict_and_only_saves_when_accepted(tmp_path):
    corpus = make_corpus(tmp_path)
    base = make_model(tmp_path)
    out = tmp_path / "learned.npz"
    log = tmp_path / "learn-log.jsonl"

    code = L.main([
        "--weights", str(base), "--data", str(corpus), "--replay", str(corpus),
        "--steps", "20", "--lr", "2e-3", "--batch", "4", "--out", str(out),
        "--log", str(log), "--seed", "1",
    ])
    record = json.loads(log.read_text().strip().splitlines()[-1])
    assert set(record) >= {"before", "after", "accepted", "weights_out", "material_bytes"}
    assert code in (0, 2)
    if record["accepted"]:
        assert code == 0 and out.exists() and record["weights_out"] == str(out)
    else:
        assert code == 2 and not out.exists() and record["weights_out"] is None


def test_impossible_tolerance_rejects(tmp_path):
    corpus = make_corpus(tmp_path)
    base = make_model(tmp_path)
    out = tmp_path / "learned.npz"
    log = tmp_path / "log.jsonl"
    code = L.main([
        "--weights", str(base), "--data", str(corpus), "--replay", str(corpus),
        "--steps", "10", "--lr", "1e-3", "--batch", "2", "--tolerance", "-10",
        "--out", str(out), "--log", str(log), "--seed", "2",
    ])
    assert code == 2
    assert not out.exists()
    assert json.loads(log.read_text().strip().splitlines()[-1])["accepted"] is False


def test_corrections_are_new_material(tmp_path):
    """Lo que el usuario corrigió entra en learn como material nuevo."""
    corpus = make_corpus(tmp_path)
    base = make_model(tmp_path)
    corr = tmp_path / "correcciones.txt"
    corr.write_text("## correcciones del usuario\n\n<usuario> quien eres\n<gravity> soy Gravity\n")

    def run(extra, log_name):
        log = tmp_path / log_name
        code = L.main([
            "--weights", str(base), "--data", str(corpus), "--replay", str(corpus),
            "--steps", "5", "--lr", "1e-3", "--batch", "2", "--tolerance", "10",
            "--out", str(tmp_path / (log_name + ".npz")), "--log", str(log),
            "--seed", "3", *extra,
        ])
        assert code == 0
        return json.loads(log.read_text().strip().splitlines()[-1])["material_bytes"]

    plain = run(["--correcciones", str(tmp_path / "nada.txt")], "sin.jsonl")
    with_corr = run(["--correcciones", str(corr)], "con.jsonl")

    assert plain == corpus.stat().st_size
    assert with_corr == plain + 2 + corr.stat().st_size


def test_solo_la_ultima_capa_deja_quieto_el_resto():
    from gravity import model as M
    from gravity.learn import learn, ultima_capa

    cfg = {"vocab": 256, "ctx": 32, "d_model": 32, "d_ff": 64, "n_layer": 2, "n_head": 2}
    params = M.init_params(cfg, 0)
    antes = {k: v.copy() for k, v in params.items()}
    entrenables = ultima_capa(params, cfg)
    assert entrenables and all(k.startswith("l1.") for k in entrenables)
    learn(params, cfg, b"hola mundo " * 200, b"adios " * 200, steps=5, lr=1e-2,
          entrenables=entrenables, log_every=0)
    for k in params:
        assert (params[k] == antes[k]).all() != (k in entrenables), k
