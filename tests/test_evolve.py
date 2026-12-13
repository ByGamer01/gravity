import numpy as np

from gravity import evolve, model
from gravity.io import save
from gravity.tokenizer import encode

TINY = {"vocab": 256, "ctx": 64, "d_model": 32, "d_ff": 64, "n_layer": 1, "n_head": 2}


def test_viable_accepts_a_finished_sentence():
    assert evolve.viable("hola. soy gravity, una ia pequeña.", "hola")


def test_viable_rejects_short_unfinished_or_looping_text():
    assert not evolve.viable("de nada", "gracias")                    # too short
    assert not evolve.viable("esto no acaba en puntuacion", "x")       # no final mark
    assert not evolve.viable("la la la la la la la.", "x")            # repeated 4-gram
    assert not evolve.viable("<usuario> hola", "hola")                # marker leaked
    assert not evolve.viable("dos\nlineas.", "x")                     # more than one line
    assert not evolve.viable("x" * 400, "x")                          # too long


def test_viable_rejects_a_copy_of_the_prompt():
    assert not evolve.viable("me llamo david.", "me llamo david")


def test_load_pairs_parses_the_dialogue_corpus():
    pairs = evolve.load_pairs("data/chat")
    # 118 de base más las que el usuario añada con `gravity corregir`
    assert len(pairs) >= 118
    # sin orden fijo: `correcciones.txt` vive en la misma carpeta y entra aquí también
    assert "hola" in [q for q, _ in pairs]
    assert all(a and q for q, a in pairs)


def test_synthetic_corpus_keeps_the_chat_format():
    text = evolve.synthetic_corpus([("hola", "hola. ¿qué tal?")]).decode()
    assert text.startswith("<usuario> hola\n<gravity> hola. ¿qué tal?")
    assert text.endswith("\n")


def test_score_reply_is_a_log_probability():
    params = model.init_params(TINY, 0)
    cfg = dict(TINY)
    prompt = [int(i) for i in encode("<usuario> hola\n<gravity> ")]
    reply = [int(i) for i in encode("hola.")]
    score = evolve.score_reply(params, cfg, prompt, reply)
    assert np.isfinite(score)
    assert score < 0  # log-probabilities of a random model are tiny


def test_cli_rejects_a_round_that_keeps_nothing(tmp_path):
    base = save(tmp_path / "tiny.npz", model.init_params(TINY, 0), dict(TINY))
    prompts = tmp_path / "prompts.txt"
    prompts.write_text("hola\nqué tal\n", encoding="utf-8")
    code = evolve.main([
        "--weights", str(base), "--prompts", str(prompts),
        "--replay", "data/chat", "--guard", "data/seed/moderno.txt",
        "--rounds", "1", "--steps", "5", "--batch", "2", "--candidates", "1",
        "--out", str(tmp_path / "out.npz"), "--log", str(tmp_path / "log.jsonl"),
    ])
    assert code == 2
    assert not (tmp_path / "out.npz").exists()

def test_one_round_never_mutates_the_weights_it_was_given():
    """Una ronda rechazada no debe tocar los pesos con los que empezó."""
    params = model.init_params(TINY, 0)
    cfg = dict(TINY)
    antes = {k: v.copy() for k, v in params.items()}
    evolve.one_round(
        params, cfg, ["hola", "que tal"], b"<usuario> hola\n<gravity> hola.\n" * 20,
        keep_from=-1e9, steps=4, lr=1e-2, batch=2, k=1, seed=0, verbose=False,
    )
    assert all(np.array_equal(antes[k], params[k]) for k in antes)
