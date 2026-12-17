"""Interface language: English by default, Spanish if selected.

    from .idioma import t
    t("no hay nada que guardar", "nothing to save")

Chosen in the TUI right after the theme (or with /language) and stored in
~/.gravity/settings.json. It only changes interface text: the language the
model answers in depends on what its weights were trained on.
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
    """The saved language, or English if none has been chosen."""
    from .modos import leer_ajustes

    return poner(leer_ajustes().get("language", "en"))
