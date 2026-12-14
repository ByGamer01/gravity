"""MCP en los dos sentidos y la voz, sin micrófono ni red."""

import io
import json
import sys

import pytest

from gravity import mcp, model, repl, voz
from gravity.io import save

TINY = {"vocab": 256, "ctx": 32, "d_model": 32, "d_ff": 64, "n_layer": 1, "n_head": 2}


@pytest.fixture
def gravity_por_mcp(tmp_path):
    """Gravity como servidor MCP en otro proceso, con su casa aparte."""
    base = save(tmp_path / "tiny.npz", model.init_params(TINY, 0), dict(TINY), meta={"name": "gravity"})
    cliente = mcp.ClienteMCP(sys.executable, ["-m", "gravity", "mcp", "--weights", str(base)],
                             env={"GRAVITY_HOME": str(tmp_path / "casa")}, timeout=60)
    yield cliente
    cliente.cerrar()


def test_otra_ia_usa_gravity_por_mcp(gravity_por_mcp):
    nombres = {h["name"] for h in gravity_por_mcp.herramientas()}
    assert {"hablar", "memoria"} <= nombres
    assert gravity_por_mcp.llamar("hablar", {"mensaje": "me llamo Ana"}) == "encantado, Ana. me acuerdo."
    assert "Ana" in gravity_por_mcp.llamar("memoria")
    assert gravity_por_mcp.llamar("no_existe").startswith("error:")


def test_gravity_usa_un_mcp_y_atajos(tmp_path, monkeypatch):
    base = save(tmp_path / "tiny.npz", model.init_params(TINY, 0), dict(TINY), meta={"name": "gravity"})
    casa = tmp_path / "casa"
    casa.mkdir()
    # El MCP que usa es otro Gravity: basta para probar el camino entero.
    (casa / "mcp.json").write_text(json.dumps({"mcpServers": {"otro": {
        "command": sys.executable, "args": ["-m", "gravity", "mcp", "--weights", str(base)],
        "env": {"GRAVITY_HOME": str(tmp_path / "otra-casa")}}}}), "utf-8")
    (casa / "atajos.json").write_text(json.dumps({"¿Qué sabe el otro?": {
        "servidor": "otro", "herramienta": "memoria"}}), "utf-8")
    monkeypatch.setattr(mcp, "CASA", casa)
    out = io.StringIO()
    s = repl.Sesion(base, out=out, color=False, stats=False)
    try:
        s.linea("/mcp")
        assert "otro" in out.getvalue()
        s.linea("/mcp otro")
        assert "hablar" in out.getvalue()
        s.linea('/mcp otro hablar {"mensaje": "me llamo Luis"}')
        assert "encantado, Luis" in out.getvalue()
        assert "Luis" in s.preguntar("que sabe el otro")  # el atajo, sin tildes ni signos
        s.linea("/mcp nadie memoria")
        assert "no he podido usar nadie/memoria" in out.getvalue()
    finally:
        s.cerrar()


@pytest.mark.parametrize("frase, orden", [
    ("gravity apaga la luz", "apaga la luz"), ("Oye Gravity, ¿qué hora es?", "que hora es"),
    ("gravity", ""), ("pon música", None), ("la gravedad de la tierra", None),
])
def test_palabra_de_activacion(frase, orden):
    assert voz.tras_palabra(frase, ("gravity",)) == orden


def test_el_bucle_despierta_y_contesta():
    dicho = []

    class Fake:
        def hablar(self, t):
            dicho.append(t)

    t = iter([0.0, 0.0, 1.0, 1.0, 20.0, 20.0, 30.0])
    frases = ["hola qué tal", "gravity", "me llamo Ana", "y esto no", "gravity ¿cómo me llamo?"]
    voz.bucle(iter(frases), lambda o: f"r:{o}", Fake(), ("gravity",), reloj=lambda: next(t))
    assert dicho == ["dime", "r:me llamo Ana", "r:como me llamo"]


def test_lo_que_se_dice_sin_emojis():
    assert voz.para_decir("⏰ **saca** la ropa") == "saca la ropa"


def test_el_centro_atiende_a_un_satelite(tmp_path):
    import threading
    import urllib.request
    from urllib.parse import unquote

    from gravity import ui

    class OidoFalso:
        def transcribir(self, pcm):
            assert len(pcm) == 32000  # 1 s de PCM 16 bits a 16 kHz, tal cual llegó
            return "me llamo Ana"

    class AltavozFalso:
        def sintetizar(self, texto):
            return b"RIFF" + texto.encode()

    base = save(tmp_path / "tiny.npz", model.init_params(TINY, 0), dict(TINY), meta={"name": "gravity"})
    srv, interfaz = ui.crear_servidor("127.0.0.1", 0, clave="k", weights=str(base),
                                      oido=OidoFalso(), altavoz=AltavozFalso())
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/api/voz"
    try:
        pet = urllib.request.Request(url, data=b"\0" * 32000, headers={"X-Gravity-Clave": "k"})
        with urllib.request.urlopen(pet) as r:
            assert unquote(r.headers["X-Gravity-Texto"]) == "me llamo Ana"
            assert unquote(r.headers["X-Gravity-Respuesta"]) == "encantado, Ana. me acuerdo."
            assert r.read() == b"RIFFencantado, Ana. me acuerdo."
        sin_clave = urllib.request.Request(url, data=b"\0" * 10)
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(sin_clave)
        assert e.value.code == 401
        enorme = urllib.request.Request(url, data=b"\0" * (ui.MAX_AUDIO + 2), headers={"X-Gravity-Clave": "k"})
        with pytest.raises((urllib.error.HTTPError, urllib.error.URLError, ConnectionError)) as e:
            urllib.request.urlopen(enorme)
    finally:
        srv.shutdown()
        interfaz.sesion.cerrar()
