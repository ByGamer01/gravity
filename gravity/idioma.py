"""El idioma de la interfaz: inglés por defecto, español si lo eliges.

    from .idioma import t
    t("no hay nada que guardar", "nothing to save")

Se elige en el TUI justo después del tema (o con /idioma) y queda en
~/.gravity/ajustes.json. Solo cambia los textos de la interfaz: lo que responde
el modelo depende de con qué idioma se entrenaron sus pesos.
"""

from __future__ import annotations

IDIOMAS = {"en": "English", "es": "Español"}
ACTUAL = "en"


def t(es: str, en: str) -> str:
    return es if ACTUAL == "es" else en


def poner(codigo: str) -> str:
    global ACTUAL
    ACTUAL = codigo if codigo in IDIOMAS else "en"
    return ACTUAL


def cargar() -> str:
    """El idioma guardado, o inglés si no se ha elegido ninguno."""
    from .modos import leer_ajustes

    return poner(leer_ajustes().get("idioma", "en"))
