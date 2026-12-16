"""Learning from a mistake: it is recorded, the correction is written, and the guard decides."""

import json
import numpy as np
import pytest

from gravity import corregir, model
from gravity.learn import aprender

TINY = dict(model.DEFAULTS, vocab=256, ctx=32, d_model=32, d_ff=64, n_layer=1, n_head=2)


def test_corregir_writes_the_error_and_the_training_pair(tmp_path):
    errores = tmp_path / "errores.jsonl"
    pares = tmp_path / "correcciones.txt"
    reg = corregir.apuntar("quien eres", "soy un caballero", "soy Gravity", errores, pares)

    assert reg["pregunta"] == "quien eres"
    assert reg["mal"] == "soy un caballero"
    assert reg["bien"] == "soy Gravity"
    linea = json.loads(errores.read_text().strip())
    assert linea["bien"] == "soy Gravity"

    texto = pares.read_text()
    assert "<usuario> quien eres" in texto
    assert "<gravity> soy Gravity" in texto
    # the wrong answer does NOT go into training
    assert "caballero" not in texto


def test_corregir_appends_and_keeps_one_header(tmp_path):
    errores = tmp_path / "e.jsonl"
    pares = tmp_path / "c.txt"
    corregir.apuntar("a", "mal a", "bien a", errores, pares)
    corregir.apuntar("b", "mal b", "bien b", errores, pares)
    texto = pares.read_text()
    assert texto.count("## correcciones del usuario") == 1
    assert texto.count("<usuario>") == 2
    assert len(errores.read_text().strip().splitlines()) == 2


def test_corregir_refuses_empty_or_identical_text(tmp_path):
    with pytest.raises(SystemExit):
        corregir.apuntar("quien eres", "x", "", tmp_path / "e.jsonl", tmp_path / "c.txt")

    with pytest.raises(SystemExit):
        corregir.apuntar("soy gravity", "x", "Soy Gravity", tmp_path / "e.jsonl",
                         tmp_path / "c.txt")


def test_learning_never_mutates_the_weights_it_was_given():
    """Regression: AdamW trains in place, so a rejection was not a no-op and the
    service kept serving modified weights. `aprender` copies."""
    params = model.init_params(TINY, 0)
    antes = {k: v.copy() for k, v in params.items()}
    material = b"Gravity aprende en local, sin nube y sin GPU. " * 60
    otro, _, _ = aprender(params, TINY, material, material, steps=2, lr=1e-3)

    for k, v in params.items():
        assert np.array_equal(v, antes[k]), k

    assert any(not np.array_equal(v, antes[k]) for k, v in otro.items())
