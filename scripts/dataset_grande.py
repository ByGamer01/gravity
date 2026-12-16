"""Gravity's large dataset: Spanish (and some English), under open licenses.

    pip install datasets
    python scripts/dataset_grande.py                       # -> data/grande/
    python scripts/dataset_grande.py --wiki-mb 600 --dialogue 0.15

Four sources, each for what it contributes:

  * **Spanish Wikipedia** (`wikimedia/wikipedia`, CC BY-SA 4.0): knowledge.
  * **Project Gutenberg books** (public domain, `scripts/gutenberg_es.py`):
    good writing, long sentences, narration.
  * **OpenAssistant oasst2** and **Aya** (Apache 2.0), Spanish subset only:
    question-and-answer conversation, in Gravity's format
    (`<usuario> …` / `<gravity> …`). Replies claiming to be another assistant
    (OpenAssistant, ChatGPT, Aya…) are dropped: Gravity is called Gravity.
  * The project's own dialogues in `data/chat` still come in via `data/mixto`.

The exam (the last 64 kB of `data/mixto`, the end of Don Quixote) must not
appear in training: any document containing a piece of it is discarded, from
every source. That way the new model's `val_bpb` is truly comparable with the
published model's 1.832.

Code: programming dialogues under open licenses (self-oss-instruct,
CodeAlpaca, CodeFeedback) and English educational text (Cosmopedia v2).

Reasoning (`--reasoning-mb`, `--math-mb`): multi-turn and
instruction-following conversations from SmolTalk (smol-magpie-ultra,
smol-constraints, everyday-conversations; Apache 2.0), GSM8K problems solved
step by step (MIT) and math explanations from FineMath (ODC-By). All in
English: the Spanish version comes from `scripts/traducir.py`, with
Qwen2.5-7B (Apache 2.0), because the translated GSM8K sets on the Hub declare
no license.

English: the same sources in English (Wikipedia, Gutenberg, oasst2 and Aya),
weighted below Spanish by default (`--wiki-en-mb 250` vs `--wiki-mb 400`):
Gravity reads bytes, so it learns both with no changes.

Conversation is repeated until it makes up `--dialogue` of the total (15 % by
default): otherwise 20 MB of dialogue gets lost among hundreds of MB of
encyclopedia and the model forgets how to answer.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "scripts"))

from gutenberg_es import contaminado, muestras_del_examen  # noqa: E402

OTRO_ASISTENTE = re.compile(r"open ?assistant|chatgpt|openai|\blaion\b|\baya\b|cohere|"
                            r"\bgpt-?\d|\bbard\b|\bgemini\b|\bclaude\b", re.I)
MARCAS = ("<usuario>", "<gravity>")


def limpio(texto: str) -> str:
    texto = texto.replace("\r\n", "\n").strip()

    for m in MARCAS:  # no turn marker may sneak into the text
        texto = texto.replace(m, "")

    return re.sub(r"\n{3,}", "\n\n", texto)


def par(pregunta: str, respuesta: str, largo: int = 3000) -> str | None:
    pregunta, respuesta = limpio(pregunta), limpio(respuesta)

    if not pregunta or not respuesta or OTRO_ASISTENTE.search(respuesta):
        return None

    if len(respuesta) > largo:  # very long replies: better dropped than truncated
        return None

    return f"<usuario> {pregunta}\n<gravity> {respuesta}\n\n"


def wikipedia(destino: Path, megas: int, muestras, idioma: str = "es") -> int:
    from datasets import load_dataset

    ds = load_dataset("wikimedia/wikipedia", f"20231101.{idioma}", split="train", streaming=True)
    limite, total, fuera = megas * 1_000_000, 0, 0

    with destino.open("w", encoding="utf-8") as f:
        for art in ds:
            texto = limpio(art["text"])

            if len(texto) < 2000:  # stubs and disambiguation pages: little text, much noise
                continue

            if contaminado(texto, muestras):
                fuera += 1
                continue

            bloque = f"{art['title']}\n\n{texto}\n\n"
            f.write(bloque)
            total += len(bloque.encode("utf-8"))

            if total >= limite:
                break

    print(f"wikipedia {idioma}: {total/1e6:.0f} MB "
          f"({fuera} artículos fuera por contener el examen)")
    return total


def oasst(muestras, idioma: str = "es") -> list[str]:
    from datasets import load_dataset

    filas = list(load_dataset("OpenAssistant/oasst2", split="train"))
    por_id = {f["message_id"]: f for f in filas}
    pares = []

    for f in filas:
        if f["role"] != "assistant" or f["lang"] != idioma:
            continue

        if f.get("rank") not in (None, 0):  # the best reply to each question
            continue

        padre = por_id.get(f["parent_id"])

        if padre and padre["role"] == "prompter":
            p = par(padre["text"], f["text"])

            if p and not contaminado(p, muestras):
                pares.append(p)

    print(f"oasst2 ({idioma}): {len(pares)} pares")
    return pares


def aya(muestras, idioma: str = "es") -> list[str]:
    from datasets import load_dataset

    pares = []

    for f in load_dataset("CohereForAI/aya_dataset", split="train"):
        if f.get("language") != {"es": "Spanish", "en": "English"}[idioma]:
            continue

        p = par(f["inputs"], f["targets"])

        if p and not contaminado(p, muestras):
            pares.append(p)

    print(f"aya ({idioma}): {len(pares)} pares")
    return pares


def cosmopedia(destino: Path, megas: int, muestras) -> int:
    """Synthetic English textbooks (smollm-corpus, ODC-By): they explain well."""
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", split="train", streaming=True)
    limite, total = megas * 1_000_000, 0

    with destino.open("w", encoding="utf-8") as f:
        for fila in ds:
            texto = limpio(fila["text"])

            if len(texto) < 1000 or contaminado(texto, muestras):
                continue

            f.write(texto + "\n\n")
            total += len(texto.encode("utf-8")) + 2

            if total >= limite:
                break

    print(f"cosmopedia en: {total/1e6:.0f} MB")
    return total


def codigo(muestras, megas: int) -> list[str]:
    """Programming question -> answer with code, as a Gravity dialogue.

    self-oss-instruct (ODC-By), CodeAlpaca (CC BY 4.0) and CodeFeedback (Apache 2.0).
    """
    from datasets import load_dataset

    fuentes = [
        ("bigcode/self-oss-instruct-sc2-exec-filter-50k",
         lambda f: (f["instruction"], f["response"])),
        ("sahil2801/CodeAlpaca-20k",
         lambda f: (f["instruction"] + ("\n" + f["input"] if f["input"] else ""), f["output"])),
        ("m-a-p/CodeFeedback-Filtered-Instruction", lambda f: (f["query"], f["answer"])),
    ]
    pares, total = [], 0

    for nombre, campos in fuentes:
        antes = len(pares)

        for fila in load_dataset(nombre, split="train", streaming=True):
            p = par(*campos(fila), largo=6000)

            if p and not contaminado(p, muestras):
                pares.append(p)
                total += len(p.encode("utf-8"))

            if total >= megas * 1_000_000:
                break

        print(f"{nombre}: {len(pares) - antes} pares")

    return pares


def conversacion(mensajes, largo: int = 6000) -> str | None:
    """Multiple turns -> `<usuario> …` / `<gravity> …`, ending on Gravity."""
    partes = []

    for m in mensajes:
        if m["role"] == "system":
            continue

        texto = limpio(m["content"])

        if not texto or (m["role"] == "assistant" and OTRO_ASISTENTE.search(texto)):
            return None

        partes.append(("<usuario> " if m["role"] == "user" else "<gravity> ") + texto)

    if len(partes) < 2 or not partes[-1].startswith("<gravity>"):
        return None

    texto = "\n".join(partes) + "\n\n"
    return texto if len(texto) <= largo else None


SMOLTALK = ("smol-magpie-ultra", "smol-constraints", "everyday-conversations")


def smoltalk(muestras, megas: int) -> list[str]:
    from datasets import load_dataset

    pares = []

    for nombre in SMOLTALK:
        total, antes = 0, len(pares)

        for fila in load_dataset("HuggingFaceTB/smoltalk", nombre, split="train", streaming=True):
            c = conversacion(fila["messages"])

            if c and not contaminado(c, muestras):
                pares.append(c)
                total += len(c.encode("utf-8"))

            if total >= megas * 1_000_000 / len(SMOLTALK):
                break

        print(f"smoltalk {nombre}: {len(pares) - antes} conversaciones")

    return pares


def resuelto(respuesta: str, frase: str = "The answer is") -> str:
    """GSM8K solution without the calculator annotations (<<2*3=6>>)."""
    pasos, _, final = respuesta.partition("####")
    pasos = re.sub(r"<<[^>]*>>", "", pasos).strip()
    return f"{pasos}\n{frase} {final.strip()}." if final.strip() else pasos


def gsm8k(muestras) -> list[str]:
    from datasets import load_dataset

    pares = []

    for fila in load_dataset("openai/gsm8k", "main", split="train"):
        p = par(fila["question"], resuelto(fila["answer"]))

        if p and not contaminado(p, muestras):
            pares.append(p)

    print(f"gsm8k: {len(pares)} problemas resueltos")
    return pares


def finemath(destino: Path, megas: int, muestras) -> int:
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceTB/finemath", "finemath-4plus", split="train", streaming=True)
    limite, total = megas * 1_000_000, 0

    with destino.open("w", encoding="utf-8") as f:
        for fila in ds:
            texto = limpio(fila["text"])

            if len(texto) < 500 or len(texto) > 20000 or contaminado(texto, muestras):
                continue

            f.write(texto + "\n\n")
            total += len(texto.encode("utf-8")) + 2

            if total >= limite:
                break

    print(f"finemath en: {total/1e6:.0f} MB")
    return total


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RAIZ / "data" / "grande"))
    ap.add_argument("--wiki-mb", type=int, default=400, help="MB of Spanish Wikipedia")
    ap.add_argument("--wiki-en-mb", type=int, default=250,
                    help="MB of English Wikipedia (0 = Spanish only)")
    ap.add_argument("--book-pages", dest="libros_en_paginas", type=int, default=15,
                    help="Gutendex pages in English (32 books each)")
    ap.add_argument("--dialogue", dest="dialogo", type=float, default=0.15,
                    help="fraction of the total that must be conversation")
    ap.add_argument("--no-books", dest="sin_libros", action="store_true")
    ap.add_argument("--cosmo-mb", type=int, default=300, help="MB of English educational text")
    ap.add_argument("--code-mb", dest="codigo_mb", type=int, default=150,
                    help="MB of programming dialogue")
    ap.add_argument("--reasoning-mb", dest="razonamiento_mb", type=int, default=0,
                    help="MB of SmolTalk conversation, plus all of GSM8K (0 = none)")
    ap.add_argument("--math-mb", dest="mates_mb", type=int, default=0,
                    help="MB of FineMath explanations")
    args = ap.parse_args(argv)
    out = Path(args.out)

    out.mkdir(parents=True, exist_ok=True)
    muestras = muestras_del_examen()

    if not args.sin_libros:
        import gutenberg_es

        gutenberg_es.main(["--out", str(out / "libros")])

        if args.wiki_en_mb:
            gutenberg_es.main(["--out", str(out / "libros-en"), "--language", "en",
                               "--pages", str(args.libros_en_paginas)])

    libros = sum(p.stat().st_size for p in out.glob("libros*/*.txt"))
    wiki = wikipedia(out / "wiki-es.txt", args.wiki_mb, muestras, "es")
    pares = oasst(muestras, "es") + aya(muestras, "es")

    if args.wiki_en_mb:
        wiki += wikipedia(out / "wiki-en.txt", args.wiki_en_mb, muestras, "en")
        pares += oasst(muestras, "en") + aya(muestras, "en")

    if args.cosmo_mb:
        wiki += cosmopedia(out / "cosmopedia-en.txt", args.cosmo_mb, muestras)

    if args.codigo_mb:
        pares += codigo(muestras, args.codigo_mb)

    if args.razonamiento_mb:
        pares += smoltalk(muestras, args.razonamiento_mb) + gsm8k(muestras)

    if args.mates_mb:
        wiki += finemath(out / "finemath-en.txt", args.mates_mb, muestras)

    # repetitions so conversation reaches the requested share: d·k / (rest + d·k) = frac
    dialogo = "".join(pares).encode("utf-8")
    resto = wiki + libros
    k = max(1, round(args.dialogo * resto / ((1 - args.dialogo) * max(len(dialogo), 1))))
    (out / "dialogo.txt").write_bytes(dialogo * k)
    total = resto + len(dialogo) * k
    print(f"diálogo: {len(dialogo)/1e6:.1f} MB × {k} = {len(dialogo)*k/1e6:.0f} MB")
    print(f"TOTAL {total/1e6:.0f} MB en {out}: wiki {wiki/total:.0%}, libros {libros/total:.0%}, "
          f"diálogo {len(dialogo)*k/total:.0%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
