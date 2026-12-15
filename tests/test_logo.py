"""El logo de arranque: la luna, los datos y que no se rompa sin color."""

from gravity import logo
from gravity.io import load


def test_el_banner_lleva_los_datos_de_verdad():
    params, cfg, meta = load("weights/gravity.npz")
    texto = logo.banner("weights/gravity.npz", cfg, meta, "auto", "aprende sola", color=False)
    assert "Gravity CLI" in texto
    miles = f"{sum(v.size for v in params.values()):,}".replace(",", ".")
    assert f"{miles} parámetros" in texto
    assert "gravity.npz" in texto
    assert "backend=" in texto
    assert "Modo auto: aprende sola" in texto


def test_sin_color_no_se_cuela_ningun_escape():
    params, cfg, meta = load("weights/gravity.npz")
    texto = logo.banner("weights/gravity.npz", cfg, meta, color=False)
    assert "\x1b[" not in texto


def test_con_color_pinta_y_conserva_el_texto():
    params, cfg, meta = load("weights/gravity.npz")
    texto = logo.banner("weights/gravity.npz", cfg, meta, color=True)
    assert "\x1b[38;5;" in texto
    assert "Gravity CLI" in texto


def test_las_filas_del_sprite_cuadran():
    anchos = {len(logo._fila(fila, False)) for fila in logo.SPRITE}
    assert anchos == {len(logo.SPRITE[0]) * 2}
