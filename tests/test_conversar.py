import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from conversar import conversaciones


def test_solo_quedan_las_conversaciones_bien_formadas():
    texto = ("<usuario> hola\n<gravity> hola, dime.\n\n"
             "Aquí tienes más:\n\n"
             "<gravity> empiezo yo\n<usuario> mal\n\n"
             "<usuario> una\n<gravity> dos\n<usuario> sin respuesta\n\n"
             "<usuario> pon música\n<gravity> no tengo altavoz conectado.\n")
    assert conversaciones(texto) == [
        "<usuario> hola\n<gravity> hola, dime.\n\n",
        "<usuario> pon música\n<gravity> no tengo altavoz conectado.\n\n",
    ]


def test_la_ia_elige_la_orden():
    from conversar import orden
    assert orden("vibe", "hola")[:3] == ["vibe", "-p", "hola"]
    assert orden("agy", "hola")[0] == "agy" and "-p=hola" in orden("agy", "hola")
