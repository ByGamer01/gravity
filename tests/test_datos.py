"""Formato de los datos de razonamiento y validación de las traducciones."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from dataset_grande import conversacion, resuelto  # noqa: E402
from traducir import valida  # noqa: E402


def test_conversacion_de_varios_turnos_acaba_en_gravity():
    m = [{"role": "system", "content": "x"}, {"role": "user", "content": "Hi"},
         {"role": "assistant", "content": "Hello!"}, {"role": "user", "content": "2+2?"},
         {"role": "assistant", "content": "4"}]
    assert conversacion(m) == "<usuario> Hi\n<gravity> Hello!\n<usuario> 2+2?\n<gravity> 4\n\n"
    assert conversacion(m[:2]) is None  # sin respuesta
    assert conversacion([m[1], {"role": "assistant", "content": "I am ChatGPT"}]) is None


def test_gsm8k_sin_calculadora_y_con_respuesta_final():
    assert resuelto("48/2 = <<48/2=24>>24 clips.\n#### 72") == "48/2 = 24 clips.\nThe answer is 72."


def test_la_traduccion_conserva_los_turnos():
    original = "<usuario> How much is 2+2?\n<gravity> It is 4.\n\n"
    assert valida(original, "<usuario> ¿Cuánto es 2+2?\n<gravity> Es 4.") == \
        "<usuario> ¿Cuánto es 2+2?\n<gravity> Es 4.\n\n"
    assert valida(original, "¿Cuánto es 2+2? Es 4.") is None           # perdió las marcas
    assert valida(original, "<usuario> 2+2是多少?\n<gravity> 是4。") is None  # se fue al chino
    assert valida(original, "<usuario> ¿?\n<gravity> 4") is None        # demasiado corta


def test_examen_de_eleccion_da_porcentajes():
    import json

    from examen import EXAMEN, examinar
    from gravity import model

    cfg = dict(model.DEFAULTS, arch="k3", d_model=16, n_layer=1, ctx=128, kda_heads=2, kda_dim=8,
               d_latent=8, d_ff_expert=8, d_ff_shared=16, n_experts=4, moe_topk=2, moe=1)
    preguntas = json.loads(EXAMEN.read_text(encoding="utf-8"))
    assert len(preguntas) == 40 and all(p["bien"] != p["mal"] for p in preguntas)
    r = examinar(model.init_params(cfg), cfg, preguntas[:6])
    assert 0.0 <= r["total"] <= 1.0 and set(r) == {"total", "conocimiento"}
