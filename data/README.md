# Training data

## `data/seed/` (in the repo, ~2.1 MB)

| File | What it is | Licence |
|---|---|---|
| `quijote.txt` | *El ingenioso hidalgo don Quijote de la Mancha*, Miguel de Cervantes (1605/1615), without the Project Gutenberg header | Public domain (text from [Project Gutenberg #2000](https://www.gutenberg.org/ebooks/2000)) |
| `moderno.txt` | Original text written for this project: short, repetitive sentences in modern Spanish that give the model a voice and serve as an example of "new material" | MIT, same as the repo |

## `data/chat/` (31 kB, for the conversational model)

118 question–answer pairs in Spanish, with turn markers:

```text
<usuario> hola
<gravity> hola. soy gravity, una ia pequeña y local. ¿qué necesitas?
```

The folder holds twenty copies in rotated order (209 kB) because with less
weight the model learns the `<usuario>` and `<gravity>` markers but not the
question → answer association: this was measured, and the output was Quijote.
The `gravity-chat.npz` checkpoint is the base model continued **only** on this
folder (1,200 steps, 0.08 bits/byte: it knows it by heart), which is why it
answers. Outside the 118 pairs it improvises with what it learned before, and
sometimes it shows.

`quijote.txt` is regenerated with `python data/download.py --force`.
The Gutenberg eBook is not redistributed, only Cervantes' text, which is in
the public domain.

## `data/lecciones/` (93 kB, to teach with `/learn`)

134 short lessons about the real world and the computer, as question–answer
pairs in Gravity's voice: programming languages, the terminal, common commands,
git, the computer, the internet, AI, science and Gravity itself. Each topic file
asks every question three ways (plain, formal, without accents) in separate
blocks, so no answer sits next to its twin. `99-repaso.txt` holds one recap per
topic and goes last, so `/learn` keeps it aside as its exam (the last 15 %) and
trains on every pair. `preguntas.json` has the questions `scripts/ensenar.py`
asks before and after, including a new wording per lesson that is never taught;
`/learn` only reads `.txt` and `.md`, so it is not learned.

The lessons stay away from every area `data/examen` asks about (capitals,
continents, oceans, languages of countries, temperatures, arithmetic, units of
time), so teaching them cannot inflate the exam. Original text written for this
project with Claude, each fact checked by a second agent; MIT, same as the repo.

## Adding your own corpus

Any folder with `.txt` or `.md` files works:

```bash
python -m gravity train --data my-books/ --steps 8000
python -m gravity learn --data my-notes/ --weights weights/gravity.npz
```

Tips for a 0.6 M-parameter model:

- 1–5 MB of text already gives readable results; more data does not fix a
  model that is too small, it only saturates it.
- Repetitive text with a uniform style works better than a mix of twenty styles.
- Files are concatenated with a blank line between them: the model sees the
  corpus as a single stream of bytes.
