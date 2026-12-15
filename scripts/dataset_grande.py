"""El dataset grande de Gravity: español (y algo de inglés), con licencias abiertas.

    pip install datasets
    python scripts/dataset_grande.py                       # -> data/grande/
    python scripts/dataset_grande.py --wiki-mb 600 --dialogo 0.15

Cuatro fuentes, cada una por lo que aporta:

  * **Wikipedia en español** (`wikimedia/wikipedia`, CC BY-SA 4.0): saber cosas.
  * **Libros de Project Gutenberg** (dominio público, `scripts/gutenberg_es.py`):
    escribir bien, frases largas, narración.
  * **OpenAssistant oasst2** y **Aya** (Apache 2.0), solo la parte en español:
    conversación de pregunta y respuesta, en el formato de Gravity
    (`<usuario> …` / `<gravity> …`). Se quitan las respuestas que dicen ser
    otro asistente (OpenAssistant, ChatGPT, Aya…): Gravity se llama Gravity.
  * Los diálogos propios de `data/chat` siguen entrando por `data/mixto`.

El examen —los últimos 64 kB de `data/mixto`, el final del Quijote— no puede
aparecer en el entrenamiento: cualquier documento que contenga un trozo suyo
se descarta, en todas las fuentes. Así el `val_bpb` del modelo nuevo se compara
de verdad con el 1,832 del publicado.

Código: diálogos de programación con licencias abiertas (self-oss-instruct,
CodeAlpaca, CodeFeedback) y textos educativos en inglés (Cosmopedia v2).

Razonamiento (`--razonamiento-mb`, `--mates-mb`): conversaciones de varios
turnos y con instrucciones de SmolTalk (smol-magpie-ultra, smol-constraints,
everyday-conversations; Apache 2.0), problemas de GSM8K resueltos paso a paso
(MIT) y explicaciones de matemáticas de FineMath (ODC-By). Todo en inglés: la
versión en español sale de `scripts/traducir.py`, con Qwen2.5-7B (Apache 2.0),
porque los GSM8K traducidos que hay en el Hub no declaran licencia.

Inglés: lo mismo en inglés (Wikipedia, Gutenberg, oasst2 y Aya en inglés),
con menos peso que el español por defecto (`--wiki-en-mb 250` frente a
`--wiki-mb 400`): Gravity lee bytes, así que aprende los dos sin tocar nada.

La conversación se repite hasta pesar `--dialogo` del total (por defecto 15 %):
si no, 20 MB de diálogo se pierden entre cientos de MB de enciclopedia y el
modelo deja de saber contestar.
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
    for m in MARCAS:  # nadie puede colar una marca de turno dentro del texto
        texto = texto.replace(m, "")
    return re.sub(r"\n{3,}", "\n\n", texto)


def par(pregunta: str, respuesta: str, largo: int = 3000) -> str | None:
    pregunta, respuesta = limpio(pregunta), limpio(respuesta)
    if not pregunta or not respuesta or OTRO_ASISTENTE.search(respuesta):
        return None
    if len(respuesta) > largo:  # respuestas kilométricas: mejor fuera que cortadas
        return None
    return f"<usuario> {pregunta}\n<gravity> {respuesta}\n\n"


def wikipedia(destino: Path, megas: int, muestras, idioma: str = "es") -> int:
    from datasets import load_dataset

    ds = load_dataset("wikimedia/wikipedia", f"20231101.{idioma}", split="train", streaming=True)
    limite, total, fuera = megas * 1_000_000, 0, 0
    with destino.open("w", encoding="utf-8") as f:
        for art in ds:
            texto = limpio(art["text"])
            if len(texto) < 2000:  # esbozos y desambiguaciones: poco texto, mucho ruido
                continue
            if contaminado(texto, muestras):
                fuera += 1
                continue
            bloque = f"{art['title']}\n\n{texto}\n\n"
            f.write(bloque)
            total += len(bloque.encode("utf-8"))
            if total >= limite:
                break
    print(f"wikipedia {idioma}: {total/1e6:.0f} MB ({fuera} artículos fuera por contener el examen)")
    return total


def oasst(muestras, idioma: str = "es") -> list[str]:
    from datasets import load_dataset

    filas = list(load_dataset("OpenAssistant/oasst2", split="train"))
    por_id = {f["message_id"]: f for f in filas}
    pares = []
    for f in filas:
        if f["role"] != "assistant" or f["lang"] != idioma:
            continue
        if f.get("rank") not in (None, 0):  # la mejor respuesta de cada pregunta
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
    """Libros de texto sintéticos en inglés (smollm-corpus, ODC-By): explican bien."""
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
    """Pregunta de programación -> respuesta con código, como diálogo de Gravity.

    self-oss-instruct (ODC-By), CodeAlpaca (CC BY 4.0) y CodeFeedback (Apache 2.0).
    """
    from datasets import load_dataset

    fuentes = [
        ("bigcode/self-oss-instruct-sc2-exec-filter-50k", lambda f: (f["instruction"], f["response"])),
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
    """Varios turnos -> `<usuario> …` / `<gravity> …`, acabando en Gravity."""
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
    """Solución de GSM8K sin las anotaciones de calculadora (<<2*3=6>>)."""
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
    ap.add_argument("--wiki-mb", type=int, default=400, help="MB de Wikipedia en español")
    ap.add_argument("--wiki-en-mb", type=int, default=250,
                    help="MB de Wikipedia en inglés (0 = solo español)")
    ap.add_argument("--libros-en-paginas", type=int, default=15,
                    help="páginas de Gutendex en inglés (32 libros cada una)")
    ap.add_argument("--dialogo", type=float, default=0.15,
                    help="fracción del total que debe ser conversación")
    ap.add_argument("--sin-libros", action="store_true")
    ap.add_argument("--cosmo-mb", type=int, default=300, help="MB de textos educativos en inglés")
    ap.add_argument("--codigo-mb", type=int, default=150, help="MB de diálogo de programación")
    ap.add_argument("--razonamiento-mb", type=int, default=0,
                    help="MB de conversación de SmolTalk, más GSM8K entero (0 = nada)")
    ap.add_argument("--mates-mb", type=int, default=0, help="MB de explicaciones de FineMath")
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    muestras = muestras_del_examen()

    if not args.sin_libros:
        import gutenberg_es

        gutenberg_es.main(["--out", str(out / "libros")])
        if args.wiki_en_mb:
            gutenberg_es.main(["--out", str(out / "libros-en"), "--idioma", "en",
                               "--paginas", str(args.libros_en_paginas)])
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
    dialogo = "".join(pares).encode("utf-8")
    resto = wiki + libros
    # repeticiones para que la conversación pese lo pedido: d·k / (resto + d·k) = frac
    k = max(1, round(args.dialogo * resto / ((1 - args.dialogo) * max(len(dialogo), 1))))
    (out / "dialogo.txt").write_bytes(dialogo * k)
    total = resto + len(dialogo) * k
    print(f"diálogo: {len(dialogo)/1e6:.1f} MB × {k} = {len(dialogo)*k/1e6:.0f} MB")
    print(f"TOTAL {total/1e6:.0f} MB en {out}: wiki {wiki/total:.0%}, libros {libros/total:.0%}, "
          f"diálogo {len(dialogo)*k/total:.0%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
