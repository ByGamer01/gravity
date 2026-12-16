"""The startup logo: the moon, the model stats, and no breakage without colour."""

from gravity import logo
from gravity.io import load


def test_banner_shows_real_model_stats():
    params, cfg, meta = load("weights/gravity.npz")
    texto = logo.banner("weights/gravity.npz", cfg, meta, "auto", "aprende sola", color=False)
    assert "Gravity CLI" in texto
    miles = f"{sum(v.size for v in params.values()):,}".replace(",", ".")
    assert f"{miles} parámetros" in texto
    assert "gravity.npz" in texto
    assert "backend=" in texto
    assert "Modo auto: aprende sola" in texto


def test_no_escape_codes_without_colour():
    params, cfg, meta = load("weights/gravity.npz")
    texto = logo.banner("weights/gravity.npz", cfg, meta, color=False)
    assert "\x1b[" not in texto


def test_colour_paints_and_keeps_the_text():
    params, cfg, meta = load("weights/gravity.npz")
    texto = logo.banner("weights/gravity.npz", cfg, meta, color=True)
    assert "\x1b[38;5;" in texto
    assert "Gravity CLI" in texto


def test_sprite_rows_have_equal_width():
    anchos = {len(logo._fila(fila, False)) for fila in logo.SPRITE}
    assert anchos == {len(logo.SPRITE[0]) * 2}
