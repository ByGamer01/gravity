"""Spanish conversations and reasoning, translated with an open model.

    pip install vllm datasets          # on Colab, with a GPU
    python scripts/traducir.py --out data/grande/traducido-es.txt --smoltalk 40000
    python scripts/traducir.py --model Qwen/Qwen2.5-7B-Instruct-AWQ   # T4: int4, fits in 15 GB

Translates, one whole conversation at a time (so it keeps the thread), the
GSM8K step-by-step solutions and part of SmolTalk with Qwen2.5-7B-Instruct
(Apache 2.0). A translation is kept only if it preserves the same
`<usuario>` / `<gravity>` turns in the same order, contains no Chinese
characters (Qwen sometimes drifts into its own language) and has a
reasonable length; otherwise it is discarded entirely.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "scripts"))

MODELO = "Qwen/Qwen2.5-7B-Instruct"
SISTEMA = ("Eres un traductor profesional. Traduce al español de España todo el texto que te "
           "den. Conserva exactamente las marcas <usuario> y <gravity> al principio de cada "
           "turno, y no traduzcas números, fórmulas ni código. Devuelve solo la traducción, "
           "sin comentarios.")
TURNO = re.compile(r"^<(usuario|gravity)> ", re.M)
CJK = re.compile(r"[぀-ヿ㐀-鿿가-힯]")


def peticion(conversacion: str) -> list[dict]:
    return [{"role": "system", "content": SISTEMA},
            {"role": "user", "content": conversacion.strip()}]


def valida(original: str, traduccion: str) -> str | None:
    """The translation ready for the corpus, or None if it is unreliable."""
    t = traduccion.strip()

    if TURNO.findall(original) != TURNO.findall(t) or CJK.search(t):
        return None

    if not 0.6 <= len(t) / max(len(original.strip()), 1) <= 2.0:
        return None

    return t + "\n\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RAIZ / "data" / "grande" / "traducido-es.txt"))
    ap.add_argument("--smoltalk", type=int, default=40000, help="conversaciones de SmolTalk")
    ap.add_argument("--lote", "--batch", dest="lote", type=int, default=500, help="se guarda al acabar cada lote")
    ap.add_argument("--desde", type=int, default=0, help="saltar las ya traducidas (lo que dejó escrito <out>.hecho)")
    ap.add_argument("--modelo", "--model", dest="modelo", default=MODELO,
                    help="otro Qwen2.5 Apache 2.0, p. ej. el -AWQ para la T4")
    args = ap.parse_args(argv)

    from gutenberg_es import muestras_del_examen
    from dataset_grande import gsm8k, smoltalk
    from vllm import LLM, SamplingParams

    # ~1,500 bytes per conversation on average: the MB cap follows from the requested count
    muestras = muestras_del_examen()
    todas = gsm8k(muestras) + smoltalk(muestras, max(1, args.smoltalk * 1500 // 1_000_000))
    todas = [c for c in todas if len(c) <= 4000][args.desde:]
    import torch

    # the T4 (7.5) has no bf16: float16
    bf16 = torch.cuda.get_device_capability()[0] >= 8
    llm = LLM(args.modelo, dtype="bfloat16" if bf16 else "float16", max_model_len=8192,
              gpu_memory_utilization=0.9)
    tok = llm.get_tokenizer()
    params = SamplingParams(temperature=0.2, max_tokens=3072)
    buenas = 0

    with Path(args.out).open("w", encoding="utf-8") as f:
        for i in range(0, len(todas), args.lote):
            lote = todas[i : i + args.lote]
            prompts = [tok.apply_chat_template(peticion(c), tokenize=False,
                                               add_generation_prompt=True)
                       for c in lote]

            for c, salida in zip(lote, llm.generate(prompts, params)):
                t = valida(c, salida.outputs[0].text)

                if t:
                    f.write(t)
                    buenas += 1

            f.flush()
            hechas = args.desde + i + len(lote)
            Path(args.out + ".hecho").write_text(str(hechas))  # para retomar si la sesión se cae
            print(f"{hechas}/{args.desde + len(todas)} traducidas, {buenas} válidas", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
