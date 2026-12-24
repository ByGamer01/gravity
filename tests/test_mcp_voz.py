"""MCP in both directions and voice, without microphone or network."""

import io
import json
import sys

import pytest

from gravity import mcp, model, modos, repl, ui, voz
from gravity.io import save

TINY = {"vocab": 256, "ctx": 32, "d_model": 32, "d_ff": 64, "n_layer": 1, "n_head": 2}


@pytest.fixture
def gravity_por_mcp(tmp_path):
    """Gravity as an MCP server in another process, with its own home directory."""
    base = save(tmp_path / "tiny.npz", model.init_params(TINY, 0), dict(TINY),
                meta={"name": "gravity"})
    cliente = mcp.ClienteMCP(sys.executable, ["-m", "gravity", "mcp", "--weights", str(base)],
                             env={"GRAVITY_HOME": str(tmp_path / "casa")}, timeout=60)
    yield cliente
    cliente.cerrar()


def test_another_ai_uses_gravity_over_mcp(gravity_por_mcp):
    nombres = {h["name"] for h in gravity_por_mcp.herramientas()}
    assert {"chat", "memory"} <= nombres
    assert (gravity_por_mcp.llamar("chat", {"message": "me llamo Ana"})
            == "encantado, Ana. me acuerdo.")
    assert "Ana" in gravity_por_mcp.llamar("memory")
    assert gravity_por_mcp.llamar("no_existe").startswith("error:")


def test_mcp_and_voice_start_in_the_saved_mode_unless_told(tmp_path, monkeypatch):
    base = save(tmp_path / "tiny.npz", model.init_params(TINY, 0), dict(TINY),
                meta={"name": "gravity"})
    vistos = []

    class Espia(ui.Interfaz):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            vistos.append(self.sesion.modo.nombre)

    monkeypatch.setattr(ui, "Interfaz", Espia)
    # No MCP requests and no typed sentences: each one starts and stops at once.
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    monkeypatch.setattr(sys, "stdout", sys.stdout)  # mcp.main swaps it; restored after the test
    modos.recordar(modos.PLAN)

    for extra in ([], ["--mode", "read-only"]):
        assert voz.main(["--weights", str(base), "--typed", *extra]) == 0

    for extra in ([], ["--mode", "read-only"]):
        assert mcp.main(["--weights", str(base), *extra]) == 0

    assert vistos == ["plan", "read-only", "plan", "read-only"]


def test_gravity_uses_an_mcp_and_shortcuts(tmp_path, monkeypatch):
    base = save(tmp_path / "tiny.npz", model.init_params(TINY, 0), dict(TINY),
                meta={"name": "gravity"})
    casa = tmp_path / "casa"
    casa.mkdir()
    # The MCP server it uses is another Gravity: enough to exercise the full path.
    (casa / "mcp.json").write_text(json.dumps({"mcpServers": {"otro": {
        "command": sys.executable, "args": ["-m", "gravity", "mcp", "--weights", str(base)],
        "env": {"GRAVITY_HOME": str(tmp_path / "otra-casa")}}}}), "utf-8")
    (casa / "shortcuts.json").write_text(json.dumps({"¿Qué sabe el otro?": {
        "server": "otro", "tool": "memory"}}), "utf-8")
    monkeypatch.setattr(mcp, "CASA", casa)
    out = io.StringIO()
    s = repl.Sesion(base, out=out, color=False, stats=False)

    try:
        s.linea("/mcp")
        assert "otro" in out.getvalue()
        s.linea("/mcp otro")
        assert "chat" in out.getvalue()
        s.linea('/mcp otro chat {"message": "me llamo Luis"}')
        assert "encantado, Luis" in out.getvalue()
        # the shortcut, without accents or punctuation
        assert "Luis" in s.preguntar("que sabe el otro")
        s.linea("/mcp nadie memory")
        assert "no he podido usar nadie/memory" in out.getvalue()
    finally:
        s.cerrar()


@pytest.mark.parametrize("frase, orden", [
    ("gravity apaga la luz", "apaga la luz"), ("Oye Gravity, ¿qué hora es?", "que hora es"),
    ("gravity", ""), ("pon música", None), ("la gravedad de la tierra", None),
])
def test_wake_word(frase, orden):
    assert voz.tras_palabra(frase, ("gravity",)) == orden


def test_loop_wakes_up_and_answers():
    dicho = []

    class Fake:
        def hablar(self, t):
            dicho.append(t)

    t = iter([0.0, 0.0, 1.0, 1.0, 20.0, 20.0, 30.0])
    frases = ["hola qué tal", "gravity", "me llamo Ana", "y esto no", "gravity ¿cómo me llamo?"]
    voz.bucle(iter(frases), lambda o: f"r:{o}", Fake(), ("gravity",), reloj=lambda: next(t))
    assert dicho == ["dime", "r:me llamo Ana", "r:como me llamo"]


def test_spoken_text_has_no_emojis():
    assert voz.para_decir("⏰ **saca** la ropa") == "saca la ropa"


def test_hub_serves_a_satellite(tmp_path):
    import threading
    import urllib.request
    from urllib.parse import unquote

    from gravity import ui

    class OidoFalso:
        def transcribir(self, pcm):
            assert len(pcm) == 32000  # 1 s of 16-bit PCM at 16 kHz, as received
            return "me llamo Ana"

    class AltavozFalso:
        def sintetizar(self, texto):
            return b"RIFF" + texto.encode()

    base = save(tmp_path / "tiny.npz", model.init_params(TINY, 0), dict(TINY),
                meta={"name": "gravity"})
    srv, interfaz = ui.crear_servidor("127.0.0.1", 0, clave="k", weights=str(base),
                                      oido=OidoFalso(), altavoz=AltavozFalso())
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/api/voice"

    try:
        pet = urllib.request.Request(url, data=b"\0" * 32000, headers={"X-Gravity-Key": "k"})

        with urllib.request.urlopen(pet) as r:
            assert unquote(r.headers["X-Gravity-Text"]) == "me llamo Ana"
            assert unquote(r.headers["X-Gravity-Reply"]) == "encantado, Ana. me acuerdo."
            assert r.read() == b"RIFFencantado, Ana. me acuerdo."

        sin_clave = urllib.request.Request(url, data=b"\0" * 10)

        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(sin_clave)

        assert e.value.code == 401
        enorme = urllib.request.Request(url, data=b"\0" * (ui.MAX_AUDIO + 2),
                                        headers={"X-Gravity-Key": "k"})

        with pytest.raises((urllib.error.HTTPError, urllib.error.URLError, ConnectionError)) as e:
            urllib.request.urlopen(enorme)
    finally:
        srv.shutdown()
        interfaz.sesion.cerrar()
