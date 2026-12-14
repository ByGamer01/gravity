"""La interfaz gráfica: la página, el estado y una respuesta de verdad."""

import io
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from gravity import model, repl, ui
from gravity.io import save

TINY = {"vocab": 256, "ctx": 32, "d_model": 32, "d_ff": 64, "n_layer": 1, "n_head": 2}


@pytest.fixture()
def servidor(tmp_path):
    base = save(tmp_path / "tiny.npz", model.init_params(TINY, 0), dict(TINY), meta={"name": "gravity"})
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


def test_la_pagina_se_sirve_y_trae_el_chat(servidor):
    url, _ = servidor
    codigo, html = pedir(url, "/")
    assert codigo == 200
    assert "Gravity" in html
    assert "/api/chat" in html


def test_el_estado_dice_modelo_backend_y_modos(servidor):
    url, _ = servidor
    _, cuerpo = pedir(url, "/api/estado")
    datos = json.loads(cuerpo)
    assert "params=" in datos["modelo"]
    assert "backend=" in datos["backend"]
    assert datos["modo"] == "auto"
    assert {"auto", "plan", "bypass"} <= {m["nombre"] for m in datos["modos"]}


def test_el_chat_responde_y_no_ensucia_la_terminal(servidor):
    url, interfaz = servidor
    _, cuerpo = pedir(url, "/api/chat", {"mensaje": "hola"})
    datos = json.loads(cuerpo)
    assert isinstance(datos["respuesta"], str)
    assert datos["respuesta"].strip()
    # lo que escribe el modelo va a la página, no a la salida del servidor
    assert interfaz.sesion.out.getvalue() == ""


def test_cambiar_de_modo_desde_la_pagina(servidor):
    url, interfaz = servidor
    _, cuerpo = pedir(url, "/api/modo", {"modo": "plan"})
    datos = json.loads(cuerpo)
    assert datos["modo"] == "plan"
    assert interfaz.sesion.modo.nombre == "plan"


def test_lo_que_no_existe_da_404(servidor):
    url, _ = servidor
    with pytest.raises(urllib.error.HTTPError) as fallo:
        pedir(url, "/nada")
    assert fallo.value.code == 404


# --------------------------------------------------------------------- #
# -p: sin pantalla
# --------------------------------------------------------------------- #
def test_el_modo_plano_no_pinta_banner_ni_colores(tmp_path):
    base = save(tmp_path / "tiny.npz", model.init_params(TINY, 0), dict(TINY), meta={"name": "gravity"})
    sesion = repl.Sesion(base, out=io.StringIO(), plano=True)
    assert sesion.banner() == ""
    assert sesion.color is False
    assert sesion.stats is False


def test_run_con_p_no_imprime_adornos(tmp_path, capsys):
    base = save(tmp_path / "tiny.npz", model.init_params(TINY, 0), dict(TINY), meta={"name": "gravity"})
    guion = tmp_path / "sesion.txt"
    guion.write_text("/ayuda\n/salir\n", encoding="utf-8")
    assert repl.run(["--weights", str(base), "--entrada", str(guion), "-p"]) == 0
    salida = capsys.readouterr().out
    assert "\x1b[" not in salida          # ni un color
    assert "Gravity —" not in salida      # ni el banner
    assert "/aprender" in salida          # pero el contenido sí

def test_gravity_a_secas_abre_el_tui(monkeypatch):
    from gravity import __main__ as entrada
    from gravity import tui

    llamado = {}
    monkeypatch.setattr(tui, "main", lambda argv: (llamado.setdefault("tui", argv), 0)[1])
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("sys.stdout.isatty", lambda: True)
    assert entrada.main([]) == 0
    assert entrada.main(["--tema", "azul"]) == 0
    assert llamado["tui"] == []


def test_ui_abre_el_tui_y_web_el_navegador(monkeypatch):
    from gravity import __main__ as entrada
    from gravity import tui, ui

    llamado = {}
    monkeypatch.setattr(tui, "main", lambda argv: (llamado.setdefault("tui", argv), 0)[1])
    monkeypatch.setattr(ui, "main", lambda argv: (llamado.setdefault("web", argv), 0)[1])
    assert entrada.main(["ui"]) == 0
    assert entrada.main(["ui", "--web", "-p"]) == 0
    assert llamado == {"tui": [], "web": ["-p"]}


def test_la_p_abre_la_sesion_sin_pantalla(monkeypatch):
    from gravity import __main__ as entrada
    from gravity import repl as modulo_repl

    llamado = {}
    monkeypatch.setattr(modulo_repl, "main", lambda argv: (llamado.setdefault("repl", argv), 0)[1])
    assert entrada.main(["-p"]) == 0
    assert llamado["repl"] == ["-p"]


def test_hay_pantalla_segun_el_sistema(monkeypatch):
    import sys as sistema

    monkeypatch.setattr(sistema, "platform", "linux")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    assert ui.hay_pantalla() is False
    monkeypatch.setenv("DISPLAY", ":0")
    assert ui.hay_pantalla() is True
    monkeypatch.setattr(sistema, "platform", "darwin")
    assert ui.hay_pantalla() is True

def test_si_el_puerto_esta_ocupado_busca_uno_libre(monkeypatch, capsys):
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
    assert ui.main(["--puerto", "8765"]) == 0
    assert llamadas == [8765, 0]
    assert "ocupado" in capsys.readouterr().out


def test_fuera_de_este_equipo_sin_clave_no_arranca(tmp_path):
    base = save(tmp_path / "tiny.npz", model.init_params(TINY, 0), dict(TINY), meta={"name": "gravity"})
    with pytest.raises(ValueError):
        ui.crear_servidor("0.0.0.0", 0, weights=base, salida=io.StringIO())


def test_con_clave_la_api_la_pide_y_la_pagina_no(tmp_path):
    base = save(tmp_path / "tiny.npz", model.init_params(TINY, 0), dict(TINY), meta={"name": "gravity"})
    httpd, interfaz = ui.crear_servidor("127.0.0.1", 0, clave="s3cr3t", weights=base,
                                        salida=io.StringIO())
    hilo = threading.Thread(target=httpd.serve_forever, daemon=True)
    hilo.start()
    url = f"http://127.0.0.1:{httpd.server_address[1]}"

    def llamar(ruta, clave=None, datos=None):
        cabeceras = {"Content-Type": "application/json"}
        if clave is not None:
            cabeceras["X-Gravity-Clave"] = clave
        cuerpo = json.dumps(datos).encode() if datos is not None else None
        try:
            with urllib.request.urlopen(urllib.request.Request(url + ruta, data=cuerpo,
                                                               headers=cabeceras), timeout=30) as r:
                return r.status
        except urllib.error.HTTPError as e:
            return e.code

    try:
        assert llamar("/") == 200
        assert llamar("/api/estado") == 401
        assert llamar("/api/estado", "otra") == 401
        assert llamar("/api/chat", None, {"mensaje": "!echo hola"}) == 401
        assert llamar("/api/estado", "s3cr3t") == 200
    finally:
        httpd.shutdown()
        httpd.server_close()
        hilo.join(timeout=5)
        interfaz.cerrar()
