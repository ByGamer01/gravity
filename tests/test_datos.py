"""Reasoning data format and translation validation."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from dataset_grande import conversacion, resuelto  # noqa: E402
from traducir import valida  # noqa: E402


def test_multi_turn_conversation_ends_with_gravity():
    m = [{"role": "system", "content": "x"}, {"role": "user", "content": "Hi"},
         {"role": "assistant", "content": "Hello!"}, {"role": "user", "content": "2+2?"},
         {"role": "assistant", "content": "4"}]
    assert conversacion(m) == "<usuario> Hi\n<gravity> Hello!\n<usuario> 2+2?\n<gravity> 4\n\n"
    assert conversacion(m[:2]) is None  # no answer
    assert conversacion([m[1], {"role": "assistant", "content": "I am ChatGPT"}]) is None


def test_gsm8k_without_calculator_with_final_answer():
    assert resuelto("48/2 = <<48/2=24>>24 clips.\n#### 72") == "48/2 = 24 clips.\nThe answer is 72."


def test_translation_keeps_the_turns():
    original = "<usuario> How much is 2+2?\n<gravity> It is 4.\n\n"
    assert valida(original, "<usuario> ¿Cuánto es 2+2?\n<gravity> Es 4.") == \
        "<usuario> ¿Cuánto es 2+2?\n<gravity> Es 4.\n\n"
    assert valida(original, "¿Cuánto es 2+2? Es 4.") is None           # lost the markers
    # drifted into Chinese
    assert valida(original, "<usuario> 2+2是多少?\n<gravity> 是4。") is None
    assert valida(original, "<usuario> ¿?\n<gravity> 4") is None        # too short


def test_choice_exam_returns_percentages():
    import json

    from examen import EXAMEN, examinar
    from gravity import model

    cfg = dict(model.DEFAULTS, arch="k3", d_model=16, n_layer=1, ctx=128, kda_heads=2, kda_dim=8,
               d_latent=8, d_ff_expert=8, d_ff_shared=16, n_experts=4, moe_topk=2, moe=1)
    preguntas = json.loads(EXAMEN.read_text(encoding="utf-8"))
    assert len(preguntas) == 40 and all(p["bien"] != p["mal"] for p in preguntas)
    r = examinar(model.init_params(cfg), cfg, preguntas[:6])
    assert 0.0 <= r["total"] <= 1.0 and set(r) == {"total", "conocimiento"}


def test_sft_mask_keeps_only_replies_and_prose():
    import numpy as np

    from gravity.data import Corpus, reply_mask

    raw = b"Prosa.\n<usuario> hola\n<gravity> buenas\n<usuario> "
    kept = bytes(b for b, m in zip(raw, reply_mask(raw)) if m)
    assert kept == b"Prosa.\n<usuario> buenas\n<usuario> "
    pasted = b"<usuario> mira esto:\n \nx = 1\n<gravity> vale\n\n<usuario> otra\n"
    kept = bytes(b for b, m in zip(pasted, reply_mask(pasted)) if m)
    assert kept == b"<usuario> vale\n\n<usuario> "
    corpus = Corpus(raw * 200, val_bytes=len(raw), sft=True)
    x, y = corpus.batch(np.random.default_rng(0), 4, 32)
    assert (y == -1).any() and (y >= 0).any()
    assert set(np.unique(x)) <= set(raw)


def test_sft_validation_scores_only_replies():
    from gravity.data import Corpus

    raw = b"<usuario> hola que tal\n<gravity> bien\n\n" * 400
    _, plain = Corpus(raw, val_bytes=4096).val_batch(4, 32)
    _, y = Corpus(raw, val_bytes=4096, sft=True).val_batch(4, 32)
    assert (plain >= 0).all() and (y == -1).any() and (y >= 0).any()
    assert (y[y >= 0] == plain[y >= 0]).all()
    assert set(bytes(plain[y == -1].tolist())) <= set(b"hola que tal\n<gravity> ")
    assert set(bytes(plain[y >= 0].tolist())) <= set(b"bien\n<usuario> ")
