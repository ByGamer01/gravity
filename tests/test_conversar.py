import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from conversar import conversaciones, orden


def test_only_well_formed_conversations_remain():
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


def test_a_turn_can_hold_multi_line_code():
    texto = ("<usuario> cómo sumo una lista en python\n"
             "<gravity> con sum:\n```python\nnums = [1, 2]\n\nprint(sum(nums))\n```\n===\n"
             "Aquí va otra:\n<usuario> hola\n<gravity> hola\n===\n"
             "<usuario> ls\n<gravity> lista la carpeta.\n")
    assert conversaciones(texto) == [
        "<usuario> cómo sumo una lista en python\n<gravity> con sum:\n```python\n"
        "nums = [1, 2]\n\nprint(sum(nums))\n```\n\n",
        "<usuario> ls\n<gravity> lista la carpeta.\n\n",
    ]


def test_vibe_runs_without_tools_on_mistral_5_flash():
    from conversar import orden
    o = orden("vibe", "hola")
    assert o[o.index("--enabled-tools") + 1] == "none"
    assert o[o.index("--model") + 1] == "mistral-5-0-flash"


def test_vibe_con_razonamiento():
    o = orden("vibe", "hola", "zai-glm-5-3", "max")
    assert o[-4:] == ["--model", "zai-glm-5-3", "--thinking", "max"]
    assert "--thinking" not in orden("vibe", "hola")
