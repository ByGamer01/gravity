import numpy as np
import pytest

from gravity import cuant
from gravity import model as M
from gravity.io import load

pytestmark = pytest.mark.skipif(cuant.biblioteca() is None, reason="sin compilador de C")


@pytest.mark.parametrize("tipo,tope", [("q8", 0.02), ("q4", 0.15)])
@pytest.mark.parametrize("K,N,filas", [(64, 96, 1), (128, 256, 7), (1024, 48, 33), (48, 96, 3)])
def test_multiplicar_en_enteros_se_parece_a_float(tipo, tope, K, N, filas):
    rng = np.random.default_rng(K + N)
    w = rng.standard_normal((K, N)).astype(np.float32) * 0.05
    x = rng.standard_normal((2, filas, K)).astype(np.float32)
    y = x @ cuant.QMatriz(w, tipo)
    ref = x @ w
    assert y.shape == ref.shape
    assert np.abs(y - ref).max() <= tope * np.abs(ref).max()


@pytest.mark.parametrize("tipo", ["q8", "q4"])
def test_descuantizar_es_la_inversa(tipo):
    w = np.random.default_rng(3).standard_normal((40, 64)).astype(np.float32)
    t = cuant.QTabla(w, tipo)
    paso = np.abs(w).max() / (127 if tipo == "q8" else 7)
    assert np.abs(t[:] - w).max() <= paso
    assert t[5].shape == (64,) and t[np.array([[1, 2]])].shape == (1, 2, 64)


@pytest.mark.parametrize("tipo", ["q8", "q4"])
def test_el_modelo_cuantizado_no_deja_nada_grande_en_float(tipo):
    params, cfg, _ = load("weights/gravity.npz")
    ids = np.frombuffer("<usuario> hola\n<gravity> ".encode(), dtype=np.uint8).astype(np.int64)[None]
    ref = M.forward(params, cfg, ids)[1]
    q = cuant.aplicar(dict(params), tipo)
    en_float = [k for k, v in q.items() if isinstance(v, np.ndarray) and v.ndim > 1]
    assert en_float == []  # solo vectores (normas y sesgos) siguen en float32
    out = M.forward(q, cfg, ids)[1]
    # mismo byte más probable en casi todas las posiciones
    assert (out.argmax(-1) == ref.argmax(-1)).mean() >= (0.95 if tipo == "q8" else 0.8)
    assert len(list(M.sample_stream(q, cfg, ids[0], max_new_tokens=8, seed=0))) == 8


def test_int8_por_defecto_y_float32_si_se_pide(monkeypatch):
    monkeypatch.delenv("GRAVITY_CUANT", raising=False)
    assert cuant.tipo_pedido() == "q8"
    monkeypatch.setenv("GRAVITY_CUANT", "f32")
    p = {"w": np.ones((64, 64), np.float32)}
    assert cuant.aplicar(p)["w"] is p["w"]


def test_cargar_desde_el_fichero_sin_pasar_por_float():
    params, cfg, _ = load("weights/gravity.npz", cuant="q4")
    assert isinstance(params["wte"], cuant.QTabla)
    assert not [k for k, v in params.items() if isinstance(v, np.ndarray) and v.ndim > 1]
