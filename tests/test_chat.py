import numpy as np

from gravity import model, sample
from gravity.io import save

TINY = {"vocab": 256, "ctx": 64, "d_model": 32, "d_ff": 64, "n_layer": 1, "n_head": 2}


def test_chat_prompt_has_the_turn_markers():
    prompt = sample.CHAT_PROMPT.format(message="hola")
    assert prompt == "<usuario> hola\n<gravity> "
    assert prompt.startswith(sample.USER_MARK)
    assert prompt.rstrip().endswith(sample.BOT_MARK)


def test_chat_reply_returns_only_the_answer(tmp_path):
    path = save(tmp_path / "tiny.npz", model.init_params(TINY, 0), dict(TINY),
                meta={"name": "tiny"})
    answer = sample.chat_reply(str(path), "hola", max_tokens=12, temperature=0.0, seed=0)
    assert isinstance(answer, str)
    assert sample.USER_MARK not in answer
    assert sample.BOT_MARK not in answer


def test_visible_drops_the_next_turn_marker():
    assert sample._visible("hola. soy gravity.\n\n<usuario> ") == "hola. soy gravity.\n\n"
    assert sample._visible("hola<usuario> que tal") == "hola"
    assert sample._visible("texto normal") == "texto normal"
    # half-written marker must not leak either
    assert sample._visible("hola<us") == "hola"
