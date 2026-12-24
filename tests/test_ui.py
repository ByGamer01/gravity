"""The graphical interface: the page, the status and a real answer."""

import io
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from gravity import model, modos, repl, ui
from gravity.io import save

TINY = {"vocab": 256, "ctx": 32, "d_model": 32, "d_ff": 64, "n_layer": 1, "n_head": 2}


@pytest.fixture()
def servidor(tmp_path):
    base = save(tmp_path / "tiny.npz", model.init_params(TINY, 0), dict(TINY),
                meta={"name": "gravity"})
    httpd, interfaz = ui.crear_servidor("127.0.0.1", 0, weights=base, salida=io.StringIO())
    hilo = threading.Thread(target=httpd.serve_forever, daemon=True)
    hilo.start()
    url = f"http://127.0.0.1:{httpd.server_address[1]}"

    try:
        yield url, interfaz
    finally:
        httpd.shutdown()
        httpd.server_close()
        hilo.join(timeout=5)


def pedir(url, ruta, datos=None):
    cuerpo = json.dumps(datos).encode() if datos is not None else None
    peticion = urllib.request.Request(url + ruta, data=cuerpo,
                                      headers={"Content-Type": "application/json"})

    with urllib.request.urlopen(peticion, timeout=30) as respuesta:
        return respuesta.status, respuesta.read().decode("utf-8")


def test_page_is_served_with_the_chat(servidor):
    url, _ = servidor
    codigo, html = pedir(url, "/")
    assert codigo == 200
    assert "Gravity" in html
    assert "/api/chat" in html


def test_status_reports_model_backend_and_modes(servidor):
    url, _ = servidor
    _, cuerpo = pedir(url, "/api/status")
    datos = json.loads(cuerpo)
    assert "params=" in datos["modelo"]
    assert "backend=" in datos["backend"]
    assert datos["modo"] == "auto"
    assert {"auto", "plan", "bypass"} <= {m["nombre"] for m in datos["modos"]}


def test_chat_answers_without_polluting_the_terminal(servidor):
    url, interfaz = servidor
    _, cuerpo = pedir(url, "/api/chat", {"message": "hola"})
    datos = json.loads(cuerpo)
    assert isinstance(datos["respuesta"], str)
    assert datos["respuesta"].strip()
    # model output goes to the page, not to the server's stdout
    assert interfaz.sesion.out.getvalue() == ""


def test_switch_mode_from_the_page(servidor):
    url, interfaz = servidor
    _, cuerpo = pedir(url, "/api/mode", {"mode": "plan"})
    datos = json.loads(cuerpo)
    assert datos["modo"] == "plan"
    assert interfaz.sesion.modo.nombre == "plan"


def test_window_starts_in_the_saved_mode_unless_told(tmp_path, monkeypatch, capsys):
    base = save(tmp_path / "tiny.npz", model.init_params(TINY, 0), dict(TINY),
                meta={"name": "gravity"})

    def ctrl_c(self, *args, **kwargs):
        raise KeyboardInterrupt

    # The server stops at once, as after Ctrl-C: main() only prints its status line.
    monkeypatch.setattr(ui.ThreadingHTTPServer, "serve_forever", ctrl_c)
    monkeypatch.setattr(ui.ThreadingHTTPServer, "shutdown", lambda self: None)
    modos.recordar(modos.PLAN)
    assert ui.main(["--weights", str(base), "--port", "0", "-p"]) == 0
    assert "modo plan" in capsys.readouterr().out
    assert ui.main(["--weights", str(base), "--port", "0", "-p", "--mode", "read-only"]) == 0
    assert "modo read-only" in capsys.readouterr().out


def test_missing_route_returns_404(servidor):
    url, _ = servidor

    with pytest.raises(urllib.error.HTTPError) as fallo:
        pedir(url, "/nada")

    assert fallo.value.code == 404


# --------------------------------------------------------------------- #
# -p: headless
# --------------------------------------------------------------------- #
def test_plain_mode_prints_no_banner_or_colours(tmp_path):
    base = save(tmp_path / "tiny.npz", model.init_params(TINY, 0), dict(TINY),
                meta={"name": "gravity"})
    sesion = repl.Sesion(base, out=io.StringIO(), plano=True)
    assert sesion.banner() == ""
    assert sesion.color is False
    assert sesion.stats is False


def test_run_with_p_prints_no_decorations(tmp_path, capsys):
    base = save(tmp_path / "tiny.npz", model.init_params(TINY, 0), dict(TINY),
                meta={"name": "gravity"})
    guion = tmp_path / "sesion.txt"
    guion.write_text("/help\n/exit\n", encoding="utf-8")
    assert repl.run(["--weights", str(base), "--input", str(guion), "-p"]) == 0
    salida = capsys.readouterr().out
    assert "\x1b[" not in salida          # no colour at all
    assert "Gravity —" not in salida      # no banner
    assert "/learn" in salida          # but the content is there

def test_plain_gravity_opens_the_tui(monkeypatch):
    from gravity import __main__ as entrada
    from gravity import tui

    llamado = {}
    monkeypatch.setattr(tui, "main", lambda argv: (llamado.setdefault("tui", argv), 0)[1])
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)
    assert entrada.main([]) == 0
    assert entrada.main(["--theme", "blue"]) == 0
    assert llamado["tui"] == []


def test_ui_opens_tui_and_web_opens_browser(monkeypatch):
    from gravity import __main__ as entrada
    from gravity import tui, ui

    llamado = {}
    monkeypatch.setattr(tui, "main", lambda argv: (llamado.setdefault("tui", argv), 0)[1])
    monkeypatch.setattr(ui, "main", lambda argv: (llamado.setdefault("web", argv), 0)[1])
    assert entrada.main(["ui"]) == 0
    assert entrada.main(["ui", "--web", "-p"]) == 0
    assert llamado == {"tui": [], "web": ["-p"]}


def test_p_opens_headless_session(monkeypatch):
    from gravity import __main__ as entrada
    from gravity import repl as modulo_repl

    llamado = {}
    monkeypatch.setattr(modulo_repl, "main", lambda argv: (llamado.setdefault("repl", argv), 0)[1])
    assert entrada.main(["-p"]) == 0
    assert llamado["repl"] == ["-p"]


def test_display_detection_per_platform(monkeypatch):
    import sys as sistema

    monkeypatch.setattr(sistema, "platform", "linux")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    assert ui.hay_pantalla() is False
    monkeypatch.setenv("DISPLAY", ":0")
    assert ui.hay_pantalla() is True
    monkeypatch.setattr(sistema, "platform", "darwin")
    assert ui.hay_pantalla() is True

def test_busy_port_falls_back_to_a_free_one(monkeypatch, capsys):
    llamadas = []

    class ServidorFalso:
        server_address = ("127.0.0.1", 4242)

        def serve_forever(self):
            raise KeyboardInterrupt

        def shutdown(self):
            pass

        def server_close(self):
            pass

    class SesionFalsa:
        modo = type("M", (), {"nombre": "auto"})()

    class InterfazFalsa:
        sesion = SesionFalsa()

        def cerrar(self):
            pass

    def crear(host, puerto, **kwargs):
        llamadas.append(puerto)

        if len(llamadas) == 1:
            raise OSError(48, "Address already in use")

        return ServidorFalso(), InterfazFalsa()

    monkeypatch.setattr(ui, "crear_servidor", crear)
    monkeypatch.setattr(ui.webbrowser, "open", lambda url: True)
    assert ui.main(["--port", "8765"]) == 0
    assert llamadas == [8765, 0]
    assert "ocupado" in capsys.readouterr().out


def test_non_local_bind_without_key_refuses_to_start(tmp_path):
    base = save(tmp_path / "tiny.npz", model.init_params(TINY, 0), dict(TINY),
                meta={"name": "gravity"})

    with pytest.raises(ValueError):
        ui.crear_servidor("0.0.0.0", 0, weights=base, salida=io.StringIO())


def test_with_key_api_requires_it_but_page_does_not(tmp_path):
    base = save(tmp_path / "tiny.npz", model.init_params(TINY, 0), dict(TINY),
                meta={"name": "gravity"})
    httpd, interfaz = ui.crear_servidor("127.0.0.1", 0, clave="s3cr3t", weights=base,
                                        salida=io.StringIO())
    hilo = threading.Thread(target=httpd.serve_forever, daemon=True)
    hilo.start()
    url = f"http://127.0.0.1:{httpd.server_address[1]}"

    def llamar(ruta, clave=None, datos=None):
        cabeceras = {"Content-Type": "application/json"}

        if clave is not None:
            cabeceras["X-Gravity-Key"] = clave

        cuerpo = json.dumps(datos).encode() if datos is not None else None

        try:
            with urllib.request.urlopen(urllib.request.Request(url + ruta, data=cuerpo,
                                                               headers=cabeceras), timeout=30) as r:
                return r.status
        except urllib.error.HTTPError as e:
            return e.code

    try:
        assert llamar("/") == 200
        assert llamar("/api/status") == 401
        assert llamar("/api/status", "otra") == 401
        assert llamar("/api/chat", None, {"message": "!echo hola"}) == 401
        assert llamar("/api/status", "s3cr3t") == 200
    finally:
        httpd.shutdown()
        httpd.server_close()
        hilo.join(timeout=5)
        interfaz.cerrar()
