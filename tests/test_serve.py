"""The HTTP service: usable by another AI, and /learn respects the guard."""

import json
import threading
import urllib.error
import urllib.request

import pytest

from gravity import model
from gravity.io import save
from gravity.serve import Motor, _handler

TINY = dict(model.DEFAULTS, vocab=256, ctx=32, d_model=32, d_ff=64, n_layer=1, n_head=2)

TEXTO = ("Gravity es un modelo local pequeño que aprende de lo que le das. "
         "Cada persona puede dejarlo entrenando con sus notas y su código. ") * 40


@pytest.fixture()
def servicio(tmp_path):
    from http.server import ThreadingHTTPServer

    pesos = save(tmp_path / "gravity.npz", model.init_params(TINY, 0), TINY,
                 meta={"name": "gravity"})
    motor = Motor(pesos, aprender=True, out=tmp_path / "aprendido.npz",
                  log=tmp_path / "learn.jsonl", steps=3)
    servidor = ThreadingHTTPServer(("127.0.0.1", 0), _handler(motor, None))
    hilo = threading.Thread(target=servidor.serve_forever, daemon=True)
    hilo.start()
    base = f"http://127.0.0.1:{servidor.server_address[1]}"

    try:
        yield base, motor, tmp_path
    finally:
        servidor.shutdown()
        servidor.server_close()
        hilo.join(timeout=2)


def _get(url):
    with urllib.request.urlopen(url, timeout=10) as r:
        return json.load(r)


def _post(url, payload):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})

    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def test_health_says_what_is_loaded(servicio):
    base, _, _ = servicio
    info = _get(base + "/health")
    assert info["ok"] is True
    assert info["model"] == "gravity"
    assert info["params"] > 0
    assert info["can_learn"] is True
    assert info["ram_mb"] > 0


def test_generate_returns_text_and_time(servicio):
    base, _, _ = servicio
    out = _post(base + "/generate", {"prompt": "Hola", "max_tokens": 8, "temperature": 0.5})
    assert isinstance(out["text"], str)
    assert out["bytes"] == len(out["text"].encode())
    assert out["seconds"] >= 0


def test_chat_mode_wraps_the_marks_and_cuts_them(servicio):
    base, _, _ = servicio
    out = _post(base + "/generate?chat=1", {"prompt": "hola", "max_tokens": 8})
    assert "<usuario>" not in out["text"]
    assert "<gravity>" not in out["text"]


def test_learn_refuses_material_that_is_too_short(servicio):
    base, _, _ = servicio
    out = _post(base + "/learn", {"text": "hola"})
    assert out["accepted"] is False
    assert "2 kB" in out["error"]


def test_learn_reports_the_exam_and_only_saves_when_accepted(servicio):
    base, motor, tmp = servicio
    out = _post(base + "/learn", {"text": TEXTO, "steps": 5})
    assert "before" in out and "after" in out
    assert isinstance(out["accepted"], bool)

    if out["accepted"]:
        assert (tmp / "aprendido.npz").exists()
        assert out["after"]["new_bpb"] < out["before"]["new_bpb"]

    log = (tmp / "learn.jsonl").read_text().strip().splitlines()
    assert json.loads(log[-1])["source"] == "serve"


def test_token_is_required_when_configured(tmp_path):
    from http.server import ThreadingHTTPServer

    pesos = save(tmp_path / "gravity.npz", model.init_params(TINY, 0), TINY,
                 meta={"name": "gravity"})
    motor = Motor(pesos, aprender=False, log=tmp_path / "l.jsonl", steps=1)
    servidor = ThreadingHTTPServer(("127.0.0.1", 0), _handler(motor, "secreto"))
    hilo = threading.Thread(target=servidor.serve_forever, daemon=True)
    hilo.start()
    base = f"http://127.0.0.1:{servidor.server_address[1]}"

    try:
        with pytest.raises(urllib.error.HTTPError) as sin:
            _get(base + "/health")

        assert sin.value.code == 401

        req = urllib.request.Request(base + "/health", headers={"Authorization": "Bearer secreto"})

        with urllib.request.urlopen(req, timeout=10) as r:
            assert json.load(r)["ok"] is True
    finally:
        servidor.shutdown()
        servidor.server_close()
        hilo.join(timeout=2)


def test_learn_is_closed_without_the_flag(tmp_path):
    from http.server import ThreadingHTTPServer

    pesos = save(tmp_path / "gravity.npz", model.init_params(TINY, 0), TINY,
                 meta={"name": "gravity"})
    motor = Motor(pesos, aprender=False, log=tmp_path / "l.jsonl", steps=1)
    servidor = ThreadingHTTPServer(("127.0.0.1", 0), _handler(motor, None))
    hilo = threading.Thread(target=servidor.serve_forever, daemon=True)
    hilo.start()
    base = f"http://127.0.0.1:{servidor.server_address[1]}"

    try:
        with pytest.raises(urllib.error.HTTPError) as cerrado:
            _post(base + "/learn", {"text": TEXTO})

        assert cerrado.value.code == 403
    finally:
        servidor.shutdown()
        servidor.server_close()
        hilo.join(timeout=2)


def test_watcher_learns_new_files_once(tmp_path):
    """The watcher learns each new file once and does not repeat."""
    from gravity.serve import revisar_carpeta

    pesos = save(tmp_path / "gravity.npz", model.init_params(TINY, 0), TINY,
                 meta={"name": "gravity"})
    motor = Motor(pesos, aprender=True, out=tmp_path / "o.npz", log=tmp_path / "l.jsonl", steps=2)
    carpeta = tmp_path / "notas"
    carpeta.mkdir()
    (carpeta / "a.md").write_text(TEXTO, encoding="utf-8")
    (carpeta / "pequeno.txt").write_text("hola", encoding="utf-8")  # < 2 kB: ignored
    (carpeta / "binario.exe").write_bytes(b"\x00\x01" * 4000)  # extension not allow-listed

    vistos = set()
    primera = revisar_carpeta(motor, carpeta, vistos)
    assert primera["nuevos"] == 1
    assert primera["detalle"][0]["fichero"] == "a.md"

    segunda = revisar_carpeta(motor, carpeta, vistos)
    assert segunda["nuevos"] == 0


def test_chat_completions_speaks_openai(servicio):
    base, _, _ = servicio
    out = _post(base + "/v1/chat/completions", {
        "model": "gravity",
        "messages": [{"role": "system", "content": "ignored"},
                     {"role": "user", "content": "hola"},
                     {"role": "assistant", "content": "buenas"},
                     {"role": "user", "content": [{"type": "text", "text": "¿qué tal?"}]}],
        "max_tokens": 8, "seed": 1,
    })
    assert out["object"] == "chat.completion"
    msg = out["choices"][0]["message"]
    assert msg["role"] == "assistant" and isinstance(msg["content"], str)
    assert "<usuario>" not in msg["content"] and "<gravity>" not in msg["content"]
    assert out["choices"][0]["finish_reason"] in ("stop", "length")
    usage = out["usage"]
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]


@pytest.mark.parametrize("payload", [
    {"messages": []},
    {"messages": [{"role": "assistant", "content": "hola"}]},
    {"messages": [{"role": "user", "content": "hola"}], "stream": True},
])
def test_chat_completions_rejects_bad_requests(servicio, payload):
    base, _, _ = servicio
    with pytest.raises(urllib.error.HTTPError) as e:
        _post(base + "/v1/chat/completions", payload)
    assert e.value.code == 400
