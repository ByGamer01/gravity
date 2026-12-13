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
