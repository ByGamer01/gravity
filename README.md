# Gravity

**A tiny local AI.** About 644 k trained parameters, **588 kB** of weights, **45 MB of RAM**, **1,024 bytes of context**, no dependency beyond NumPy, running on a laptop, an old Linux box or a Raspberry Pi. **One model**: the attention is KDA and the MLP is a latent MoE with SiTU-GLU, the Kimi K3 block, with no learned positions (the recurrence gives the order) and DeepSeek V3's auxiliary-loss-free expert balancing.

No PyTorch, no CUDA, no tokenizer, no cloud to run it. The code that writes the text is plain NumPy with the forward and backward passes written by hand. (PyTorch is optional, and only for training faster on a GPU; see [Training with PyTorch](#training-with-pytorch-faster-on-a-gpu).)

**Authors:** [Shacortes](https://github.com/Shacortes) and [ByGamer01](https://github.com/ByGamer01) · **License:** MIT (code and weights) · **Open weights:** [`weights/gravity.npz`](weights/), a single 588 kB file that both writes and converses

```console
$ python3 -m pip install numpy
$ python3 -m gravity "En un lugar de la Mancha" --seed 42
En un lugar de la Mancha, y aun a los del rostro, que pudiera en su
rostro alguno, con todo esto, a lo que el que dicen palos dos ha sido
contenido a la mar, sangre luego en su lado, y te hasta entradas. Y,
diciendo con prim
```

That is the literal output of the model in `weights/` (temperature 0.8, `--seed 42`). Gravity speaks Spanish: the syntax of *Don Quijote*, sentences that hold up one at a time, and an idea that gets lost by the third line. That is exactly what fits in ~644 k parameters, nothing dressed up.

---

## Why it exists

Language models have become huge, and with them the idea that "local AI" means *almost* local: 4 GB of weights, a GPU, a twenty-minute download. Gravity goes to the other extreme on purpose:

- **It fits on a Raspberry Pi Zero** and never needs the internet.
- **It can be trained from scratch in half an hour** on an ordinary laptop CPU.
- **It can be read end to end** in an afternoon. No magic hidden in a library.
- **It learns new text** on the device, with a brake that stops it from breaking itself, and logs every attempt.

The goal is a device in the spirit of [Troko](https://trokotec.com/troko/): a small desk companion that runs on a Raspberry Pi with 1–5 GB of RAM, which you can also talk to from your phone and use to automate things. It is a serious educational toy: reproducible, measured, and honest about what it cannot do.

## What it is and what it is not

| It is | It is not |
|---|---|
| A ~0.65 M-parameter language model trained on Spanish text and dialogue | An assistant that knows facts |
| A reproducible experiment from end to end (~30 min of CPU) | A ChatGPT replacement |
| A readable implementation of a modern block (KDA, latent MoE, RMSNorm, AdamW) | A product |
| A continual-learning loop with a before/after exam | A model that "improves itself" with no checks |

It writes Spanish in the voice of *Don Quijote* and of the sentences we trained it on. **It does not know facts**: ask who discovered America and it will improvise with the same confidence it uses to describe a windmill. The [choice exam](#the-choice-exam-does-it-know-or-only-write-nicely) puts a number on that: 65 % where chance is 50 %, and only 50 % on knowledge questions.

## How it works

Tokenizing by bytes is the decision that makes everything else possible: **256 symbols, no vocabulary file, no out-of-vocabulary words, no Unicode normalisation**. Any language, any emoji, any text file becomes bytes, and the model predicts them one after another.

```
bytes → wte[idx]                     (no learned positions: KDA's recurrence gives the order)
      → [ RMSNorm → KDA (delta-rule linear attention) → +residual
          RMSNorm → latent MoE with SiTU-GLU          → +residual ] × 2
      → RMSNorm → logits = h · wteᵀ        (head tied to the embeddings)
```

| Hyperparameter | Value |
|---|---|
| Vocabulary | 256 (bytes) |
| Context | 1,024 bytes, no learned positions (NoPE) |
| `d_model` | 128 |
| Layers | 2 |
| KDA | 4 heads × 32 |
| MoE | 8 experts, top-2, latent 48, shared expert 256 |
| Parameters | **775,400** stored, of which 131,072 are the all-zero position table: **644,328** trained |

The NumPy implementation is [`gravity/model.py`](gravity/model.py) (embeddings, loss, sampling) and [`gravity/k3.py`](gravity/k3.py) (KDA, latent MoE, SiTU-GLU, forward and backward by hand). [`gravity/optim.py`](gravity/optim.py) is AdamW with decoupled weight decay and global gradient clipping. Each piece is explained in [Gravity with the Kimi K3 architecture](#gravity-with-the-kimi-k3-architecture-piece-by-piece).

Weights are stored as **int8 with one scale per tensor** ([`gravity/io.py`](gravity/io.py)): 0.83 bytes per parameter instead of 4, for a quality loss below 0.01 bits/byte.

## Measured numbers

| Measure | Value |
|---|---|
| Parameters | **644,328** trained (775,400 stored) |
| Checkpoint on disk | **588 kB** (int8 + one scale per tensor) |
| Peak RAM while writing | **45 MB** |
| Writing speed | **≈ 1,800 bytes/s** (Apple M-series, `gravity bench`, 300 bytes) |
| Held-out validation (end of the *Quijote*) | **1.668 bits/byte** (previous 128-byte model: 1.832) |
| Dialogue it was trained on (`data/chat`) | 0.025 bits/byte |
| Choice exam | **65 %** (chance: 50 %; previous model: 55 %) |
| Checkpoint load | 0.03 s |

These come from `make bench`, `make eval` and `scripts/examen.py`, not estimates. On a Raspberry Pi the same `make bench` gives you your own numbers: expect the same RAM and a few times less speed, because the model does not change, only the processor. Speed barely changes between 1 and 8 cores: with matrices this small, the time goes to Python moving them around, so single-core speed is what counts.

## How big Gravity can get

Two things that get confused:

- **More data does not make the model bigger.** Size is set by `d_model`, `n_layer` and the expert widths; the corpus does not touch those numbers. More text improves what the model knows at that size, not its size.
- **The file is not the RAM.** `weights/gravity.npz` is int8, but loading dequantizes it to float32: **4 bytes per parameter** in memory. Underneath there is a fixed floor of ~27 MB for Python + NumPy, paid once.

Measured with [`scripts/medir_tamanos.py`](scripts/medir_tamanos.py) and `gravity bench` on an Apple Silicon laptop (CPU only). RAM does not depend on how busy the machine is; speed does.

| Size | Parameters | File (int8) | Peak RAM | Writing speed |
|---|---|---|---|---|
| Python + NumPy, no model | — | — | **27 MB** | — |
| the shipped model | 644,328 | 588 kB | **45 MB** | 1,800 B/s |
| | 7.5 M | 6.3 MB | 125 MB | ~6× slower |
| | 15.8 M | 13.5 MB | **187 MB** | **636 B/s** |
| | 31.7 M | 26.3 MB | 345 MB | ~18× slower |
| | 48 M | 40 MB | 496 MB | ~31× slower |
| | 125 M (estimated) | 125 MB | ~550 MB | — |

What that means for the target device, **a Raspberry Pi with 2 GB**:

- **RAM is not the limit.** Leaving ~800 MB for the OS, Vosk (50–300 MB) and the window server, ~1.2 GB remains for the model. Gravity keeps the weights in int8 in RAM (see [below](#int8-and-int4-weights-like-llamacpp)), so that is ~1 B parameters, or ~1.9 B in int4; a 0.5 B model is ~560 MB in int8 and ~310 MB in int4.
- **Speed is the limit on the device.** In Gravity a token is a byte, so 2,000 tokens/s is ~400 words per second. A person reads ~5 words per second and a speech synthesizer says ~15 bytes per second, so 100–200 B/s is plenty for a voice assistant. The integer kernels of [int8/int4 weights](#int8-and-int4-weights-like-llamacpp) already do the multiplying in C with NEON; what remains between bytes is Python overhead, and taking the whole inference loop there is expected to give another 5–10×.
- **Training compute is the limit on quality.** Bigger only helps if the model sees enough text; see [Training](#train-your-own-gravity).
- **Below 27 MB of RAM is not possible with this implementation**: that is the Python + NumPy floor, not Gravity's.

The first step past that plan is already in the repo: [`weights/gravity-d512.npz`](weights/README.md#the-large-gravity-partly-trained), with 37 M parameters, trained on 1.2 GB of text. It is a **half-trained** checkpoint (step 12,000 of 56,000, 2.039 bits/byte) and does not answer coherently yet. On the Mac it uses 109 MB of RAM in int8 (221 MB in float32) and writes about 110–140 bytes/s. The default model does not change.

### int8 and int4 weights, like llama.cpp

Gravity does what llama.cpp and the GGUF files do: the weights stay **in int8 or int4 in RAM** and are multiplied **as integers**, never turned into float32. Every weight matrix, the byte table `wte` and the position table `wpe` included, is stored in blocks of 32 values with one scale per block (the `Q8_0` and `Q4_0` formats). Only the 1-D vectors (normalisation gains and biases, under 0.1 % of the weights) stay in float32, as in a GGUF. The input of each matrix product is also quantized to int8 per block, and each block is an integer dot product written in C ([`gravity/cuant.c`](gravity/cuant.c)) with ARM NEON: two `vdotq_s32` per block on CPUs with dot-product instructions (Raspberry Pi 5, Apple), widening multiplies on the Pi 4, plain C elsewhere. Four output columns are computed at once with separate accumulators, as ggml does.

The C file compiles itself the first time with the system's `cc` (Raspberry Pi OS ships it) and is cached in `~/.cache/gravity/`; without a compiler Gravity warns and stays in float32. Loading reads one array at a time from the `.npz`, so the whole model is never in float32, and learning (`/learn`, the autopilot, `serve /learn`) reads the float weights from disk only while it trains.

```bash
python -m gravity sample ...                    # int8 (Q8_0): the default
GRAVITY_QUANT=q4 python -m gravity sample ...   # int4 (Q4_0): half the RAM again
GRAVITY_QUANT=f32 python -m gravity sample ...  # float32, as before
```

Measured on an Apple M6 (200 bytes generated; RAM is the whole process, ~36 MB of which is Python + NumPy):

| Model | Format | Peak RAM | Bytes/s | Choice exam | Held-out *Quijote* |
|---|---|---|---|---|---|
| `gravity-d512.npz` (37 M) | float32 | 221 MB | 108 | 70 % | 2.017 bpb |
| | **int8** | **109 MB** | 112 | 70 % | 2.016 bpb |
| | int4 | 91 MB | 143 | 70 % | 2.026 bpb |
| `gravity.npz` (0.8 M) | float32 | 46 MB | 1,190 | 65 % | 1.697 bpb |
| | **int8** | 43 MB | 658 | 65 % | 1.698 bpb |
| | int4 | 43 MB | 723 | 57 % | 1.807 bpb |

int8 costs nothing measurable. int4 is fine on the 37 M model and hurts the tiny one, as expected: the fewer the weights, the more each rounding error counts. On the Mac, NumPy's float32 uses Apple's matrix coprocessor, so the integer kernel only ties or wins on the bigger model; a Raspberry Pi has no such coprocessor, and that is where integer dot products pay off. The tiny model is slower in int8 because each product is so small that the call into C costs more than the arithmetic. Not yet measured on a physical Pi.

## Remembering you straight away

Learning in the weights is slow and the exam may reject it; a personal assistant has to remember now. Before calling the model, Gravity checks its memory (`gravity/recuerdos.py`, in `~/.gravity/recuerdos.json`, only on your machine). The commands are in Spanish, like the model:

```
> me llamo Lucía                → encantado, Lucía. me acuerdo.
> mi color favorito es el azul  → apuntado: tu color favorito es el azul.
> recuerda que Toby es mi perro → apuntado: Toby es mi perro.
> ¿qué sabes de mí?             → esto sé de ti: …
> ¿quién escribió el Quijote?   → (whatever the model says)
> no, fue Cervantes             → entendido: «fue Cervantes». la próxima vez lo diré así.
> quien escribio el quijote     → fue Cervantes
> olvida lo que sabes de mí
```

And when it does not know something, it says so:

```
> ¿quién ganó el mundial de 1982?
no lo sé. si me dices la respuesta, me la guardo.
> Italia
gracias, me lo guardo: «Italia». la próxima vez te lo digo.
> ¿quién ganó el mundial de 1982?
Italia
```

To decide whether it knows, Gravity writes the answer without showing it and measures how much the question helps (bits/byte of the answer without the question minus with it). If the question barely helps (below 0.3), the answer is filler it would say to anything, and it answers «no lo sé» ("I don't know"). Everything it learns this way is also written to `~/.gravity/MEMORY.md`, readable at a glance.

The correction also goes into the autopilot's material, so over time it reaches the weights. It works the same in the terminal, in the phone window and on Telegram.

## Learning from its mistakes, one by one

```bash
python -m gravity fix "¿quién eres?" \
    --wrong "soy un caballero andante" --right "soy Gravity, un modelo local"
```

That records the mistake in `weights/errores.jsonl` (question, wrong answer, right answer) and writes the correction as a dialogue pair in `data/chat/correcciones.txt`, which is training text like any other. With `--apply` it is trained on the spot, behind the same exam as always.

With `--last-layer-only` only the last layer moves. On the shipped model that is the only thing that changes the answer («¿para qué sirve Troko?» → «Troko es un robot de escritorio…»), but it costs 0.06–0.08 bits/byte of replay and the brake (0.05) rejects it: with 0.66 M parameters, putting a single fact into the weights always makes it forget something. That is what the memory above is for.

Two decisions that are not about style:

- **It never trains on the wrong answer.** Training on what was wrong teaches it to repeat it; what gets learned is the correction. The mistake is kept so it can be read and counted, not for the gradient.
- **A single correction rarely passes the exam** at this size, and the buffer mix matters as much as the step. With 3.9 kB of new material (correction included), replay from `data/mixto`, 200 steps at `lr 1·10⁻⁴` and a tolerance of 0.05:

| new material in the buffer | new text | replay | verdict |
|---|---|---|---|
| half (`--ratio 0.5`) | 2.021 → 1.939 bpb | +0.086 | **rejected** |
| a quarter (`--ratio 0.25`) | 2.021 → 1.926 bpb | +0.050 | accepted, at the limit |
| a fifth (default) | 2.291 → 2.189 bpb | +0.039 | **accepted, with margin** |

That is why `learn` and `fix --apply` use `lr 1·10⁻⁴`, 200 steps and a fifth of new material. `learn` reads `data/chat/correcciones.txt` by default (`--corrections` for another path), so corrections are learned without passing them by hand.

What is learned shows in the form, not in the wisdom. After `gravity fix "quien eres" --right "soy Gravity, un modelo pequeno que vive en tu ordenador"` and one pass of `learn`, the base model answered that question with `seiscientos cuarenta y cuatro mil` and the trained one with `soy gravity, un modelo de lenguaje diminuto…` (2.347 → 2.308 bits/byte on the pair itself). It still does not generalise, but it stops answering with the *Quijote*.

A real bug that came out of this and is fixed: `learn` used to train **in place**, so a rejected round left the weights touched in memory, and the server kept serving them even though they were not saved. It now copies before training, pinned by `test_learning_never_mutates_the_weights_it_was_given`.

## Learning from what you give it, and serving other AIs

### Learning by itself, from a folder

```bash
python -m gravity serve --learn --watch ~/mis-notas --out weights/gravity.npz
```

Every `--every` seconds it looks at that folder and learns new files (`.txt`, `.md`, `.dart`, `.py`, `.ts`, `.js`, `.json`, `.csv`, over 2 kB). Everything goes to the same log: `weights/learn-log.jsonl`.

**It learns with a brake.** Each file is split into material and exam; if after training it does not know the new material better, or the old text gets worse by more than 0.05 bits/byte, **the weights are not touched** and the reason is logged. Measured: 2.330 → 2.089 bits/byte on the new text, and the replay of the old text also improved.

Mind the RAM while learning: writing with the 0.66 M model takes **45 MB**, learning peaks at **~200 MB** (AdamW keeps two copies of the gradient). On a Pi, learn at night or in short batches.

### Teaching it 134 lessons in one command

[`data/lecciones/`](data/README.md) holds 134 short lessons about the real world and the computer (what Dart is, what `grep` does, what a commit is…). [`scripts/ensenar.py`](scripts/ensenar.py) talks to Gravity through its own REPL session: three questions per lesson (two taught wordings, plain and formal, and one never taught), then `/learn data/lecciones` (again with half and then a quarter of the steps if the forgetting brake rejects it), `/save` to a copy, and the same questions to that copy as saved.

```bash
pip install cupy-cuda12x        # your own NVIDIA PC (cupy-cuda13x on CUDA 13); skip on Colab, which has CuPy
hf download ByGamer/gravity-0.5b gravity-05b.npz --local-dir weights
python scripts/ensenar.py --weights weights/gravity-05b.npz --quick   # checks it all runs
python scripts/ensenar.py --weights weights/gravity-05b.npz
```

The original file is never written: the learned model goes to `weights/gravity-05b-learned.npz` and every answer, before and after, to `weights/gravity-05b-learned.json`, rewritten after each phase. The 0.5B needs an NVIDIA GPU with at least 16 GB (under 20 GB it learns in batches of 4 instead of 8; on a laptop CPU one `/learn` step takes about 4 minutes); the small models run on the CPU too.

### Letting another AI use it

`python -m gravity serve` starts an HTTP server on `127.0.0.1:8000` with the standard library only:

```console
$ curl -s localhost:8000/health
{"ok": true, "model": "gravity", "arch": "k3", "params": 660712, "ram_mb": 45.9, "can_learn": true}

$ curl -s localhost:8000/generate -H 'Content-Type: application/json' \
       -d '{"prompt": "En un lugar de la Mancha", "max_tokens": 40}'
{"text": ", de hierro se\npuede ser en el aire; y a", "bytes": 40, "seconds": 0.089}

$ curl -s localhost:8000/learn -H 'Content-Type: application/json' \
       -d '{"text": "...your notes or your code..."}'
{"before": {"new_bpb": 2.330}, "after": {"new_bpb": 2.089}, "accepted": true}
```

- `GET /health`: model, architecture, parameters and RAM.
- `POST /generate`: text; with `?chat=1` it uses the dialogue markers and trims at the next turn.
- `POST /v1/chat/completions`: OpenAI Chat Completions format, so any OpenAI client works by setting its `base_url` to the server (no streaming; `system` messages are ignored).
- `POST /learn`: only if started with `--learn`, and it goes through the same exam.
- `--token secret` requires `Authorization: Bearer secret`; by default it listens on localhost only.

With that, an agent like [`crew`](https://github.com/ByGamer01/crew) or any script can use Gravity as one more local tool.

## Can it write code?

It can learn **the shape of a language**; it cannot be a programming assistant. That is arithmetic, not opinion.

**Data:** the Dart SDK and Flutter are BSD-3-Clause; `scripts/corpus_dart.py` extracts **3,356 files and 63.5 MB of real Dart** from them (licence headers and generated files removed), split into train and validation **by file**. The large dataset also includes coding dialogues with open licences (see [Datasets](#datasets)).

**The ceiling, which is what matters:**

| Size | What to expect with code |
|---|---|
| 0.66 M (today) | Knows there are braces and `;`. Nothing more. |
| 12 M | **Dart with correct syntax**: closes braces, declares types, uses `Widget` and `build`. Sometimes a correct line; almost never a correct method. |
| 100–300 M | Useful completion of short lines in a fixed style. Starts compiling now and then. |
| 1–7 B | Now you can say "it knows Dart". That is the size of the code models you use daily, **100,000 times** these weights. |

What Gravity **can** do today, at 0.66 M and with no GPU, is be the cheap local model that classifies, routes, formats or rewrites a short sentence inside a bigger flow. That needs a narrow, measurable task, not 12 M parameters.

## Installation

You only need Python 3.10+ and NumPy.

### Linux (Debian, Ubuntu, Raspberry Pi OS)

```bash
sudo apt install -y python3 python3-numpy      # packaged numpy, nothing to compile
./scripts/install_linux.sh                      # or by hand, and it tries "Hola"
```

If you prefer to isolate it:

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e .
```

### macOS / Windows

```bash
cd gravity
python3 -m pip install -e .     # numpy comes as a dependency
gravity "Hola, Gravity."        # and from any folder
```

On Windows, WSL2 works the same as Linux.

Optional extras: `pip install -e '.[voice]'`, `'.[torch]'` (faster GPU training), `'.[gpu]'` (CuPy), `'.[dev]'` (tests).

### `gravity` versus `python -m gravity`

Installed with `pip install -e .`, the `gravity` command works from any folder and finds the repository's weights by itself (`--weights` or the `GRAVITY_WEIGHTS` variable win if set).

`python -m gravity` only works **from inside the repository** unless the package is installed. From `~`, Python mistakes the folder `~/gravity` for a package and replies `No module named gravity.__main__`. That is Python searching the current directory first, not a Gravity bug.

## Usage

```bash
python -m gravity                             # open the full-screen TUI
python -m gravity -t                          # the line-by-line CLI (logo, model and `>`)
python -m gravity ui --web                    # the window, in the browser
python -m gravity ui --mobile                 # the same window, for your phone (with a key)
python -m gravity telegram --chats <id>       # talk to it and get reminders on Telegram
python -m gravity voice                       # talk to it out loud, like Alexa
python -m gravity mcp                         # MCP server over stdio, for Claude and other AIs
python -m gravity -p                          # no screen: plain text only (Raspberry, SSH)
python -m gravity "En un lugar" --max-tokens 200 --temperature 0.8 --top-k 40
python -m gravity --chat "hola"               # one reply in dialogue format, then exit
python -m gravity info                        # what is inside the checkpoint
python -m gravity bench                       # speed, memory, size
python -m gravity eval --data data/seed       # bits per byte
python -m gravity train --help                # train from scratch
python -m gravity learn --data mis-notas/     # learn new text
python -m gravity evolve                      # improve itself, with a verifier
```

With `make`:

```bash
make sample   # talk to the model
make test     # tests + numerical gradients
make train    # train from scratch (~30 min)
make learn    # learn whatever you left in data/mis-notas/
make evolve   # the model writes, filters its answers and takes the exam
make bench    # numbers for this machine
```

## Train your own Gravity

```bash
python -m gravity train --data my-books/ --steps 15000 --batch 24 \
  --d-model 128 --n-layer 2 --ctx 128 --lr 6e-3
```

It takes as long as your CPU takes. On the Apple Silicon laptop where the shipped model was trained (CPU only): 46 M tokens in ~33 minutes. Every `--eval-every` steps it evaluates, keeps the best checkpoint and logs everything to a `.log.jsonl` you can plot with no tools.

To fine-tune the chat, add `--sft`. The user's message (every line of it, pasted code included) and the `<gravity> ` marker are then not targets: the loss falls only on Gravity's replies and on the `<usuario>` marker that ends them, so the model learns to answer and to stop, not to imitate the user. The validation loss that picks the saved checkpoint is masked the same way. Text without markers trains as usual, so a mixed corpus still works. It works the same with `gravity.torch_train`.

```bash
python -m gravity train --resume weights/gravity.npz --data data/chat --sft --lr 1e-4 --steps 500
```

### With a GPU through CuPy (Colab, NVIDIA)

The same NumPy code runs on the GPU with **CuPy**:

```bash
pip install cupy-cuda12x
GRAVITY_BACKEND=cupy python -m gravity train --d-model 256 --n-layer 6 --ctx 256 ...
```

The backend is chosen with `GRAVITY_BACKEND` **before starting**; if CuPy fails, the program says so and carries on on the CPU. A saved checkpoint loads straight onto the GPU in float32 (the int8 kernels are CPU code), so the REPL, `/learn` and `eval` run there too. There is a ready notebook in [`notebooks/gravity_colab.ipynb`](notebooks/gravity_colab.ipynb).

Measured on a 40 GB A100 (batch 128, ctx 128): 0.66 M → 34k tok/s; 3.9 M → 17k; 15.7 M → 10k; 37 M → 7k. With 15.8 M, ctx 256 and batch 256 it reaches 21k tok/s. CuPy walks KDA one token at a time, which leaves the GPU mostly idle; that is why there is a PyTorch trainer.

### Training with PyTorch (faster on a GPU)

[`gravity/torch_train.py`](gravity/torch_train.py) trains **the same model**, same weight names, same `.npz`, so the Raspberry keeps running NumPy only. PyTorch is needed to train, not to talk.

```bash
pip install torch
python -m gravity.torch_train --data data/grande data/mixto --d-model 512 --n-layer 8 \
  --kda-heads 16 --kda-dim 32 --moe-experts 16 --d-latent 128 --d-ff-expert 256 \
  --d-ff-shared 1024 --ctx 512 --batch 24 --fp16 --compile    # same arguments as train, plus these
```

What makes it fast:

- **KDA in chunks**, the WY form of the delta rule that K3's kernels use: inside a chunk of 64 tokens the recurrence unrolls into a triangular solve, and only a loop of T/64 steps remains between chunks.
- **No overflow, no clamping.** The trained models drive some forget gates to almost zero (log α down to −22 per step, in 3–30 % of channels), so the gates cannot be clipped to make the maths easier. Decays are computed pairwise only inside sub-chunks of 16; between sub-chunks they are split at the boundary, `e^{L_r−L_j} = e^{L_r−m}·e^{m−L_j}`, both factors ≤ 1, and become a matrix product.
- **All experts in one batched matmul**, padded to the busiest expert: exact, no dropped tokens, and one GPU sync per layer instead of one per expert.
- `--compile` (`torch.compile` of KDA), `--bf16` (A100/H100) or `--fp16` with loss scaling (T4), and TF32 on CUDA. KDA itself always runs in float32.

Measured (KDA forward + backward, one layer, D=768, ctx 1024, batch 16, A100): 182 ms token by token → **57 ms** chunked and compiled. Whole training step on a **T4**, compiled and in fp16: 15.9 M parameters at ctx 512 → **~18k tok/s**; 37 M → **~9.8k tok/s**.

[`tests/test_torch.py`](tests/test_torch.py) checks in float64 that the loss, every gradient and the DeepSeek V3 balancing match NumPy (whose gradients are checked against finite differences), across chunk sizes, padding, sub-chunk boundaries and near-zero forget gates. mHC (`--hyper`) is not supported in the PyTorch trainer yet.

### On Colab from the terminal

With the [Colab CLI](https://pypi.org/project/google-colab-cli/) there is no browser involved; each step is one line:

```bash
colab new -s gravity --gpu A100          # or T4: slower, ~7x cheaper per hour
colab ssh -s gravity -- 'git clone https://github.com/ByGamer01/gravity.git && cd gravity && bash scripts/colab.sh profile'
colab ssh -s gravity -- 'cd gravity && DATA_ARGS="--reasoning-mb 400 --math-mb 50 --dialogue 0.5" bash scripts/colab.sh data'
colab ssh -s gravity -- 'cd gravity && bash scripts/colab.sh translate'
colab ssh -s gravity -- 'cd gravity && MODULE=gravity.torch_train EXTRA="--fp16 --compile" D=512 L=8 bash scripts/colab.sh train'
colab stop -s gravity    # the machine spends compute units while it exists
```

Two things learned the hard way: **a Colab session dies after 24 hours** and takes everything in `/content` with it, so download checkpoints as they improve (or mount Drive) and keep runs under ~22 h (`--minutes 1320`); and the big GPUs are sometimes simply unavailable ("Service Unavailable"), while the T4 almost always is.

### Datasets

[`scripts/dataset_grande.py`](scripts/dataset_grande.py) builds the large training set, every source with an open licence:

| Source | Licence | What it brings |
|---|---|---|
| Spanish and English Wikipedia (`wikimedia/wikipedia`) | CC BY-SA 4.0 | knowing things |
| Project Gutenberg books (Spanish and English) | public domain | writing well, long sentences |
| OpenAssistant oasst2, Aya (Spanish and English parts) | Apache 2.0 | question-and-answer dialogue |
| Cosmopedia v2 (`smollm-corpus`) | ODC-By | textbook-style explanations |
| self-oss-instruct, CodeAlpaca, CodeFeedback | ODC-By, CC BY 4.0, Apache 2.0 | programming dialogue |
| SmolTalk: smol-magpie-ultra, smol-constraints, everyday-conversations (`--reasoning-mb`) | Apache 2.0 | multi-turn conversation, following instructions |
| GSM8K, solved step by step (with `--reasoning-mb`) | MIT | reasoning through arithmetic word problems |
| FineMath 4+ (`--math-mb`) | ODC-By | maths explained |

Every dialogue is converted to Gravity's turn format (`<usuario> …` / `<gravity> …`, several turns allowed, always ending on Gravity). Answers that claim to be another assistant (ChatGPT, OpenAssistant, Claude…) are dropped: Gravity is called Gravity. Dialogue is repeated until it weighs `--dialogue` of the total (15 % by default, 50 % for the conversation-focused run). The validation tail of `data/mixto` (the end of the *Quijote*) never appears in training: any document containing a piece of it is discarded, so `val_bpb` stays comparable with the shipped 1.832.

The hand-written dialogues of `data/chat` can be added to: [`scripts/conversar.py`](scripts/conversar.py) asks Antigravity (`--ai agy`, the default) or Mistral Vibe (`--ai vibe`) for handfuls of conversations on random home topics (timers, reminders, cooking…), and keeps a conversation only if it starts with the user, alternates turns and is no duplicate. It writes as it goes, so a run can be stopped at any time (`--calls`, `--threads`); mind the terms of use of the generator before publishing the output.

There are no Spanish reasoning datasets on the Hub with a declared licence, so [`scripts/traducir.py`](scripts/traducir.py) translates GSM8K and SmolTalk conversations with **Qwen2.5-7B-Instruct** (Apache 2.0) on vLLM; on a T4, the `-AWQ` int4 version fits in 15 GB. Whole conversations are translated at once so the thread is kept, and a translation is kept only if it has the same turns in the same order, no CJK characters (Qwen sometimes drifts into Chinese) and a sane length. Progress survives a dead session: every `--lote` (500 by default) conversations the output is flushed and the count written to `<out>.hecho`, so a rerun with `--desde $(cat <out>.hecho)` picks up after the last completed batch; `--batch` and `--model` are the English aliases of `--lote` and `--modelo`.

### The choice exam: does it know, or only write nicely?

Bits per byte say how well a model writes, not whether it knows what is true. [`scripts/examen.py`](scripts/examen.py) asks the 40 questions in [`data/examen/eleccion.json`](data/examen/eleccion.json): knowledge, maths, logic, common sense and conversation, each with a right answer and a wrong one of almost identical form ("La capital de Francia es París." / "… es Roma."). The model "chooses" the one that costs it fewer bits after the question. Chance is 50 %.

```bash
python scripts/examen.py --weights weights/gravity.npz other.npz --answers
```

| Model | Total | Knowledge | Maths | Logic | Common sense | Conversation |
|---|---|---|---|---|---|---|
| **shipped now, ctx 1,024, NoPE** | **65 %** | 50 % | 62 % | 75 % | 50 % | 88 % |
| previous shipped, ctx 128 | 55 % | 50 % | 62 % | 62 % | 33 % | 62 % |
| 15.8 M, general data, step 13,000 | 60 % | 60 % | 38 % | 50 % | 50 % | 100 % |

All of them are near chance on knowledge: they write Spanish, they do not know things. The 15.8 M model recognises a fitting conversational reply every time, but asked "¿Cuál es la capital de Francia?" it writes the opening of a Wikipedia article about a town in Salamanca. That was the reason for the conversation-focused run below.

### Where training is now

The next model is **0.5 B parameters** (counted with the trainer's own `n_params`: **475,599,648**), a scale-up of the same recipe: D=1536, 12 layers, KDA 24 heads × 64, 64 experts top-2 (latent 256, expert 256, shared 3072), ctx 1,024 so that whole multi-turn conversations fit. It is trained with the PyTorch trainer on the 1.2 GB set where **half is dialogue**, followed by a Spanish fine-tune on the translated conversations. It will replace `weights/gravity.npz` only if it beats it on the choice exam and on the held-out *Quijote*, and the RAM and speed cost on a Pi will be stated here. **The target format is int4** (Q4_0, `GRAVITY_QUANT=q4`): ~310 MB on the device instead of ~560 MB in int8, with the quality cost measured on the 37 M checkpoint as the warning of what to expect. The 37 M `gravity-d512.npz` stays in `weights/` as the half-trained step towards it.

## Self-learning, with a brake

`learn` is the part people expect and the one usually oversold. Here it does something concrete:

1. It reads your new text and keeps 15 % aside as an exam (text the model has not seen).
2. It mixes the material with the original corpus (**replay**) so it does not forget how to write: by default a fifth of the buffer is new text and the rest is replay.
3. It trains 200 steps with AdamW and a low learning rate (`1·10⁻⁴`).
4. It checks two things: does it know the new text better? Did the old text get worse by more than 0.05 bits/byte?
5. **If it fails either exam, the old weights stay.** If it passes, it saves a new checkpoint.

```console
$ python -m gravity learn --data data/seed/moderno.txt --replay data/mixto
correcciones: 0.1 kB de data/chat/correcciones.txt
base: d_model=128 layers=2 heads=4 ctx=128 params=660,712 | moe 8 experts, top-2 | weights/gravity.npz | 3.9 kB of new material
before | new 2.291 bpb | replay 0.897 bpb
  learn step 50/200 | loss 1.183
  learn step 100/200 | loss 1.137
  learn step 150/200 | loss 1.097
  learn step 200/200 | loss 1.086
after  | new 2.189 bpb (-0.102) | replay 0.936 bpb (+0.039)
verdict: ACCEPTED (needs new<before and replay delta <= +0.050)
saved weights/gravity-learned.npz (589 kB)
```

It dropped 0.10 bits per byte on the unseen piece (−5 %) for 0.04 on the old text. When the exam goes badly, it says so:

```console
$ python -m gravity learn --data data/seed/moderno.txt --replay data/mixto --ratio 0.5
before | new 2.021 bpb | replay 0.897 bpb
after  | new 1.939 bpb (-0.082) | replay 0.984 bpb (+0.086)
verdict: REJECTED (needs new<before and replay delta <= +0.050)
```

The model did know more of the new text, but at the cost of damaging the old beyond the threshold: **it saves nothing**. A rejection is not a bug; it is the program doing its job. Every attempt, accepted or rejected, is logged in `weights/learn-log.jsonl`.

This is **not** a model that improves itself without you. It is supervised learning with a safety net, which is the only thing that can be promised honestly.

## The CLI: `gravity`

Typing `gravity` opens a full-screen TUI ([`gravity/tui.py`](gravity/tui.py)): the little moon, the model's numbers, the effort level and a `❯` box to write in. The first time, it asks for a theme (dark, light, blue or your terminal's), warns that it can be wrong and asks you to trust the folder; shift+tab changes mode, `/effort` sets how much it says and `/theme` the look. It speaks English or Spanish ([`gravity/idioma.py`](gravity/idioma.py)). `gravity -t` is the classic line-by-line CLI, `gravity -p` opens it with no decoration (Raspberry, SSH), and `gravity ui --web` opens the browser window. If there is no terminal (a pipe, a script), it gives one reply and exits.

In the line CLI the logo is a moon in space, drawn with coloured blocks in the terminal itself, next to who you are, how many parameters the model has, which weights it loaded and which backend it runs on (this capture is from the previous 128-byte model):

```console
$ gravity -t
··    ··                  Gravity CLI 0.0.1
      ██████▓▓      ··    user@machine
    ██████████▓▓  ··      660.712 parámetros · 2 capas · ctx 128 · KDA + LatentMoE
  ████████████▓▓          gravity.npz · 589 kB · backend=numpy (CPU) · 1.832 bpb
████████████▓▓    ··
  ██████████▓▓
    ██████████▓▓    ··
      ██████▓▓    ··
··

│ Modo auto: aprende, guarda lo que pasa el examen y se mejora al salir
│ Cambia con /mode, o arranca con --mode plan · gravity ui abre la ventana
│ Ctrl+C vacía la línea; dos veces seguidas sale · Ctrl+D también
> Toma mis notas: /tmp/notas-demo.txt
· me quedo con /tmp/notas-demo.txt
vale, lo dejamos.
> /exit
· aprendido: 2.888 → 1.499 bpb (repaso +0.029)
```

### What it does without commands

That example is real and measured: the model picks the path out of the message, reads it and **learns by itself**, with no `/learn` involved.

- **It learns from you.** What you write accumulates; past ~1.5 kB it runs a pass of `learn` (200 gentle steps, with the usual replay). If the exam accepts it, the checkpoint is saved then; if not, it says so and touches nothing. A path that exists inside a message ("toma mis notas: /path/x.md") goes in as material directly.
- **It learns from its mistakes.** If you correct it on the fly («no, es…», «mal», «te equivocaste»), it writes the question, the wrong answer and yours to `weights/errores.jsonl` and `data/chat/correcciones.txt`, and that is learned in the next pass. The wrong answer never enters the gradient.
- **It improves itself.** When a session with at least four turns closes, it starts a round of `evolve` in the background (with its verifier and its exam); the next session opens with the improved checkpoint, or the same one if the round was rejected.

The conversation is never blocked: the pass runs in a thread and its notices (`· aprendido: …`) appear at the start of the next turn. To turn it off: `--no-auto`, `--no-evolve`, `--auto-steps N`, `--auto-threshold bytes`, or `GRAVITY_AUTO_EVOLVE=0`.

### Modes: how much it does without asking

Like an agent with permissions, but over the only things Gravity can touch: its own weights, its corrections and its shell.

| Mode | Learns | Saves the checkpoint | Self-improves on exit | Runs `!command` |
|---|---|---|---|---|
| `auto` (default) | yes, past ~1.5 kB | if the exam accepts | with 4+ turns | yes |
| `ask` | yes | asks first | asks first | asks first |
| `plan` | no; says what it would learn | no | no | no |
| `read-only` | no | no | no | no |
| `bypass` | yes, with every message | as soon as the exam accepts | always | yes, without asking |

`read-only` also leaves the memory alone: it answers from what it already knows (`recuerdos.json`) but stores nothing new in it.

The mode is remembered between sessions in `~/.gravity/settings.json`; `--mode plan` (or `ask`, `read-only`, `bypass`) starts with another one without changing what is saved. Typing the name alone (`auto`, `plan`…) or `/mode plan` switches it; a sentence that merely *starts* with that word still goes to the model.

**`!command`** runs a command in your shell (`!ls`, `!pytest -q`) and pastes the output; the model never writes it, you do. In `plan` and `read-only` it is closed, in `ask` it asks, in `auto`/`bypass` it runs. Careful with `bypass`: there is no net there.

`read-only` also refuses `/fix`, `/learn`, `/save` and `/evolve`, and sets or clears no reminders (it still lists the pending ones).

No mode skips the forgetting exam: `bypass` decides **when** learning is attempted, not **whether** what was learned is good. If replay gets worse by more than 0.05 bits/byte, nothing is saved, not even in `bypass`.

### No screen: `gravity -p`

For a Raspberry Pi, an SSH session without colours or a service feeding it lines on standard input. `-p` (or `--plain`) prints no banner, no colours, no echo and no bytes-per-second footer: **only the output**.

```console
$ printf 'quien eres\n' | gravity -p
soy una inteligencia artificial pequeña, de pesos abiertos y sin nube.
```

### The commands are still there

| Command | What it does |
|---|---|
| `/help` | list of commands |
| `/model` | what is loaded: weights, parameters, `val_bpb` |
| `/params` | see or change `temperatura`, `top_k`, `tokens`, `seed` |
| `/learn <path> [--steps N] [--batch N]` | a manual pass; the result stays **in memory** until `/save` |
| `/save` | write the checkpoint by hand |
| `/fix <question> --right "…"` | record a mistake without waiting for the heuristic |
| `/evolve` | a round of `evolve` now, not on exit |
| `/mcp` | MCP servers and their tools (see below) |
| `/stats`, `/clear`, `/exit` | speed footer, clear screen, quit |

**Ctrl-C clears the line; twice in a row ends the session.** Ctrl-D and `/exit` also exit. History is kept in `~/.gravity/historial` (`$GRAVITY_HOME` to move it). The session does not reload by itself: if you train from another terminal, reopen it to load the new weights.

## The window: `gravity ui --web`

`gravity ui --web` serves the interface on `127.0.0.1:8765` and opens the browser: a chat window with the model inside, no Electron, no npm, nothing to install beyond NumPy.

The window is one page ([`gravity/ui.py`](gravity/ui.py), HTML, CSS and JS embedded) with the chat, a mode selector that really changes behaviour, a technical header (parameters, `val_bpb`, backend) and the notices of what it does by itself. Its API is `GET /api/status`, `GET /api/notices` (due reminders), `POST /api/chat` and `POST /api/mode`, on `http.server`. By default it only listens on `127.0.0.1`.

**On GPU inference, plainly:** the engine is NumPy, and there is a CuPy backend that uses an NVIDIA GPU if present (`GRAVITY_BACKEND=cupy`). On a Mac with Apple Silicon there is no GPU path in this project: NumPy runs on the CPU.

### From your phone: `gravity ui --mobile`

The Raspberry (or the laptop) stays at home and you talk to Gravity from your phone, on the same Wi-Fi:

```console
$ gravity ui --mobile -p
Gravity en http://127.0.0.1:8765/?k=<KEY> | backend=numpy (CPU) | modo auto
Desde el móvil (misma wifi): http://<YOUR_RASPBERRY_IP>:8765/?k=<KEY>
```

Open the second URL on your phone and it is the same window, adapted to a small screen. The key (`?k=…`) is made up at every start, or set with `--key`, and the page sends it on every call (`X-Gravity-Key`). **No key, no answer**: the API returns 401. There is no way to open it to the network without a key, because in `auto` Gravity learns from what it is told and saves its weights: anyone on your Wi-Fi could retrain it.

Peak RAM with the phone chatting and a timer set: **52 MB** for the window server, **47 MB** for the CLI with autopilot and reminders (Apple Silicon laptop, ARM64 like a Pi 4/5; not measured on a physical Pi). It does not leave your network (no tunnels, no third-party servers) and it is not encrypted: it is HTTP on your home Wi-Fi. To use it from outside, put it behind your VPN (WireGuard or Tailscale) rather than opening a port on the router.

### Reminders and timers

What a desk companion is useful for, in the CLI, the window and the phone, without commands:

```console
> recuérdame en 10 minutos que saque la ropa
hecho: te aviso a las 19:13 (en 10 min): saque la ropa
> pon un temporizador de 30 segundos
hecho: te aviso a las 19:03 (en 30 s): temporizador de 30 segundos
> qué tengo pendiente
- en 30 s: temporizador de 30 segundos
- en 10 min: saque la ropa
```

"avísame a las 18:30 de llamar a Ana" (tomorrow if the time has passed), "en media hora", "en un minuto" and "borra los recordatorios" also work. When one is due, the terminal prints `⏰ saque la ropa` and the window (or phone) shows it as a message and vibrates if the browser allows it.

**The model does not decide this.** 660 k parameters do not understand commands reliably, so these are fixed Spanish rules ([`gravity/tareas.py`](gravity/tareas.py)) checked before calling the network; if the sentence does not match, it goes to the model as usual. Reminders are saved in `~/.gravity/tareas.json` and survive closing the session.

### Over MCP: other AIs use it, and it uses yours

**Gravity as an MCP server**, for Claude or another client:

```json
{"mcpServers": {"gravity": {"command": "gravity", "args": ["mcp"]}}}
```

It offers two tools: `chat` (like writing to it: memory, «no lo sé», reminders) and `memory` (its `MEMORY.md`).

**Gravity using MCP servers**: put them in `~/.gravity/mcp.json`, in the same format as Claude. To let the Raspberry use your computer, the server is launched on the computer over SSH, with your usual SSH key (nothing goes in the repo):

```json
{"mcpServers": {"pc": {"command": "ssh",
  "args": ["<YOUR_USER>@<YOUR_COMPUTER>", "npx", "-y", "@modelcontextprotocol/server-filesystem", "<FOLDER_YOU_SHARE>"]}}}
```

A model this size cannot choose tools by itself, so you ask explicitly…

```
> /mcp                                   which MCP servers there are
> /mcp pc                                their tools
> /mcp pc list_directory {"path": "<FOLDER_YOU_SHARE>"}
```

…or with **shortcuts** from a sentence to a tool in `~/.gravity/shortcuts.json`, like Alexa routines (they work by voice too):

```json
{"apaga la luz": {"server": "casa", "tool": "luz", "arguments": {"on": false}}}
```

In `read-only` mode it uses no tools. There are templates in [`ejemplos/`](ejemplos/) with every `< >` placeholder explained: copy them to your `~/.gravity` and fill them in there, never in the repo, because they contain your machine names and paths.

### With voice, like Alexa: `gravity voice`

```bash
pip install vosk sounddevice          # hearing, offline
sudo apt install espeak-ng            # speaking (or Piper, a better voice: --piper voice.onnx)
gravity voice                         # «Gravity, ¿qué tengo pendiente?»
gravity voice --wake-word troko       # another wake word
gravity voice --typed                 # no microphone: you type, it answers out loud
```

The Spanish Vosk model (`vosk-model-small-es-0.42`, about 40 MB, from [alphacephei.com/vosk/models](https://alphacephei.com/vosk/models)) goes unzipped into `~/.gravity/vosk`. The wake word is looked for in what Vosk recognises; if you only say "Gravity", it answers «dime» and listens to the next sentence for 8 seconds. Due reminders are spoken too. Everything happens on the device: neither audio nor text leaves it.

**Voice from another device:** `gravity ui --voice` adds `POST /api/voice`: it takes 16 kHz 16-bit mono PCM (max 15 s, key required), transcribes it with Vosk and returns the spoken answer as WAV; what was heard and what was answered travel in the `X-Gravity-Text` and `X-Gravity-Reply` headers.

### On Telegram: `gravity telegram`

Like Troko: you write to it on Telegram, it answers, and when a reminder is due it reaches your phone wherever you are, not just on your home Wi-Fi.

```console
$ export GRAVITY_TELEGRAM_TOKEN=<BOTFATHER_TOKEN>   # the one @BotFather gives you
$ gravity telegram
Gravity en Telegram como @my_gravity_bot | modo auto | chats: ninguno (escríbele y te dirá tu id)
$ gravity telegram --chats <YOUR_CHAT_ID>
```

It is the same session as the window: it converses, learns (behind the same forgetting exam), understands reminders and sends `⏰ …` when due. It uses long polling (`getUpdates`): the Raspberry calls Telegram, opens no port and needs no public IP. Standard library only.

Security, plainly: anyone can write to a bot, and Gravity learns from what it receives. That is why it **only serves the chats in `--chats`** (or `$GRAVITY_TELEGRAM_CHATS`); anyone else only gets told their chat id. The token goes in an environment variable so it does not show in `ps`. Your messages pass through Telegram's servers; the model and what it learns stay on your machine. Tested against a fake API in `tests/test_telegram.py`; not tested here with a real bot, because you create the token yourself.

## Conversing: `--chat`

The same file writes and converses. `--chat` does not change model: it changes the format, wrapping your message in the two markers it was trained with (`<usuario>` and `<gravity>`) and cutting the reply at the next marker.

```console
$ gravity --chat "hola"
<usuario> hola
<gravity> hola. soy gravity, una ia pequeña y local. ¿qué necesitas?
```

That reply is real, and it is one of the pairs in `data/chat` almost word for word (0.025 bits/byte on that set): it gets greetings and the tone right, but it is not an assistant, and outside those pairs it gets lost quickly.

### How one model came to do both

There used to be two attempts and both failed on their own side: the corpus model knew no dialogue (4.50 bits/byte on the pairs) and the one continued on dialogue only **forgot Spanish** (6.76 bits/byte on the *Quijote*). The fix was to train the K3 block on a **mixed** corpus: 2.1 MB of text plus the 209 kB of dialogue repeated, 1,500 steps on from the base model.

| | corpus (*Quijote*) | dialogue |
|---|---|---|
| corpus model | 1.899 bpb | 4.504 bpb |
| dialogue model | 6.763 bpb | 0.105 bpb |
| **`gravity.npz` (mixed)** | **1.860 bpb** | 0.213 bpb |

It beats the base on its own corpus and is far better at dialogue. It loses to the dialogue specialist (0.213 against 0.105): the price of one model instead of two, written here so nobody has to find it out.

## Self-improvement: `evolve`

Yes, it improves itself, with the rules written where you can read them. A loop of *expert iteration*: the model writes answers, a programmatic verifier throws out the bad ones, the good ones become training text again, and at the end the model has to pass an exam for its new weights to be saved.

```console
$ gravity evolve --weights weights/gravity.npz --rounds 2 --steps 40 --lr 1e-4 --candidates 3 --keep-from -1.8
before | guard 0.284 bpb | pass 78% | sure -0.331 nats/byte | retention -0.099 | fidelity 76%
round 1: the model writes, the verifier chooses
  kept 35/46 replies | pass 87% (78%) | sure -0.297 (-0.331) | guard 0.280 bpb (-0.004) | retention -0.099 (-0.099) | fidelity 59% (76%) | ACCEPTED
  saved weights/gravity-v2.npz (589 kB)
round 2: the model writes, the verifier chooses
  kept 43/46 replies | pass 80% (87%) | sure -0.234 (-0.297) | guard 0.270 bpb (-0.010) | retention -0.110 (-0.099) | fidelity 53% (59%) | REJECTED
  weights of this round are discarded
done: 1/2 rounds kept
```

**The verifier** ([`gravity/evolve.py`](gravity/evolve.py)) rejects an answer if it is empty or broken UTF-8, has fewer than three words, does not end in punctuation, is over 180 bytes, repeats a 4-gram (the classic loop of a small model), leaks the turn markers or copies the question. Of the candidates per question, it keeps the one with the highest log-probability.

**The exam** is four measures, and all four must pass:

| Measure | What it punishes |
|---|---|
| `pass` | giving fewer answers that pass the verifier |
| `sure` | losing confidence in what it writes |
| `retention` | forgetting pairs it already knew: mean log-probability of its known answers, in nats/byte |
| `guard` bpb | damaging its usual text (tolerance 0.05) |

`fidelity` (the share of known answers it gets right with argmax, first 20 characters) is still measured and logged but **does not decide**: with 17 held-out pairs, one changed letter is 6 points, so harmless rounds were being rejected. Retention does not depend on one letter.

**Two bugs that came out of this, and their fixes.** First, the first exam did not look at fidelity, and three aggressive rounds (250 steps, lr 6e-4) were accepted while it forgot a little (95 % → 93 %); that is why there is a forgetting measure in the exam. Second, `one_round` trained **in place**, so a rejected round kept contaminating the next ("weights of this round are discarded" was a lie); it now copies before training, with a test that pins it.

**What this is not.** The model does not rewrite its own code or grow by itself. Its ceiling is exactly the verifier: whatever the verifier does not check, the loop can make worse without noticing. It is iteration with rejection, not recursion.

## Gravity with the Kimi K3 architecture, piece by piece

**Kimi K3** ([technical report](https://huggingface.co/moonshotai/Kimi-K3)) is a MoE with **2.8 trillion parameters** (104 billion active) and four pieces of its own; three are implemented in Gravity and the fourth is not, with the reason written down. The model is still called **Gravity**: what K3 changes is the block, not the name.

| Piece | In Gravity | How |
|---|---|---|
| **KDA** (Kimi Delta Attention) | **Yes**, [`gravity/k3.py`](gravity/k3.py) | Linear attention with the delta rule in recurrent form: a fixed `dk × dk` state per head, no softmax and no KV cache. The PyTorch trainer uses the chunked form, which is the same function. |
| **Stable LatentMoE** | **Yes** | A full-width shared expert, always active, plus top-k experts in a narrow latent space behind shared `W↓` and `W↑`. |
| **SiTU-GLU** | **Yes** | `β₁·tanh(x/β₁)·σ(x)` and `β₂·tanh(x/β₂)` with β₁=4, β₂=25: the gate and the up branch stay bounded however large the input, so the routed path (four stacked matmuls) cannot blow up. |
| **Attention Residuals** | No | It spreads the residual connection over 8 blocks of ~12 layers. With 2–8 layers there is no depth to connect. |
| **MoonEP** | Does not apply | [MoonEP](https://github.com/MoonshotAI/MoonEP) is expert parallelism across GPU nodes, a library, not an architecture; here there is a single device. |

The gradients of all three pieces are written by hand and checked against finite differences in float64, piece by piece and for the whole model ([`tests/test_k3.py`](tests/test_k3.py)). If the backward were wrong, those tests would not pass.

### The delta rule, and the detail that breaks it

```
S_t = (I − β_t k_t k_tᵀ) · Diag(α_t) · S_{t−1} + β_t k_t v_tᵀ        o_t = q_tᵀ S_t
```

The state `S` does not grow with the context: `dk × dk` numbers per head, always. That is the real reason KDA matters on a Pi (0 kB of KV cache). Generation uses that state (`kda_step`), so each byte costs O(1) instead of re-running the whole prefix: measured on the real model, **7.7× faster** (817 against 106 bytes/s at the time) and peak RAM down from 47 to **41 MB**.

The detail: **`k` and `q` are normalised to unit norm**. With unnormalised keys, the transition matrix `(I − β k kᵀ)` has eigenvalue `1 − β‖k‖²`, which with `‖k‖ ≈ 5.6` and `β ≈ 0.5` is −15: the state overflows within a few tokens. The first version of this code gave `loss = nan` at step 1 for exactly that reason. With `‖k‖ = 1` the eigenvalues are `1 − β ∈ (0, 1]` and `1`, and the recurrence is stable.

### Why this block and not the dense one

Same corpus (`data/seed`, 2.1 MB) and the same budget of **18.4 M bytes** for both, on an Apple Silicon laptop (CPU, NumPy):

| | dense (3 layers) | **KDA (2 layers), chosen** |
|---|---|---|
| Parameters | 644,224 | 660,712 |
| Checkpoint | 519 kB | 590 kB |
| Validation | 1.789 bits/byte | **1.781 bits/byte** |
| Training 18.4 M bytes | 7.5 min (40.9k tok/s) | 27.9 min (11.0k tok/s) |

The dense block is faster on the CPU; KDA wins on what matters for the project's future, **constant state and no KV cache**, and is slightly better at equal bytes seen. The dense block is still available with `--arch gpt`.

### From DeepSeek V3: balancing experts without an auxiliary loss

A MoE tends to fall for a few experts: the router sends almost everything to two or three and the rest never learn. The usual fix adds an auxiliary loss that punishes imbalance, but that loss pulls the model away from predicting well. DeepSeek V3 does it without one, and so does Gravity's latent MoE:

- each expert has a **bias** added to the router logits **only to choose** the top-k; the weight each expert gets comes from the logits without the bias;
- after each training step, the bias moves by `γ·sign(mean load − expert load)`: an underused expert goes up a little, an overloaded one goes down.

There is no new term in the loss and the gradient does not change. It is in `moe_forward`/`moe_backward` of [`gravity/k3.py`](gravity/k3.py) and in the PyTorch trainer; `gravity train` turns it on by default when training **from scratch** (`--moe-balance 0.01`, `0` to turn it off).

Measured with [`scripts/medir_equilibrio.py`](scripts/medir_equilibrio.py): two identical Gravity models (d_model 64, 2 layers, 8 experts top-2), 1,500 steps of *Quijote*, evaluated on the unseen final 10 %. "Imbalance" is the load of the busiest expert over the mean (1.0 = perfect):

| γ | imbalance (seed 0) | bits/byte | imbalance (seed 1) | bits/byte |
|---|---|---|---|---|
| 0 (no balancing) | 2.04 | 2.283 | 1.51 | 2.267 |
| 0.001 | 1.09 | 2.248 | | |
| **0.01** | **1.09** | 2.234 | **1.07** | 2.286 |
| 0.03 | 1.10 | 2.262 | | |

It balances almost perfectly and reliably; quality stays the same **within noise**. What it buys is that no expert is left dead when Gravity grows. The shipped `weights/gravity.npz` was trained before and has no bias.

**Adding it to an already trained model is worse.** Tried on the shipped model: 1,500 more steps (lr 5·10⁻⁴), one with the bias added at zero and one without as a control. On the unseen final 64 kB:

| | unseen validation | seed corpus | dialogue |
|---|---|---|---|
| shipped | 1.832 | 1.883 | 0.215 |
| fine-tune without balancing | 1.833 | 1.860 | 0.175 |
| fine-tune with balancing | 1.862 | 1.891 | 0.192 |

With balancing it loses 0.03 bits/byte against the control: the experts were already specialised. Balancing is for training from the start.

### From DeepSeek V4: mHC (`--hyper`)

**mHC**, *manifold-constrained hyper-connections*:

- instead of **one** residual stream there are `n` (V4 uses 4);
- each sublayer reads a convex mix of the streams (`pre_w`) and writes its output spread among them (`post_w`);
- the streams are recombined with a matrix `B` built from logits with **Sinkhorn**, so that it is **doubly stochastic**;
- by Birkhoff's theorem every doubly stochastic matrix is a convex combination of permutations, so its spectral norm is ≤ 1: across many layers the signal can neither grow nor die out.

It is in [`gravity/hc.py`](gravity/hc.py) and is turned on with `--hyper 4`. The gradients of Sinkhorn and of both mixes are checked against finite differences in float64 (worst relative error 1.9·10⁻⁸ for Sinkhorn, 4.4·10⁻⁴ for the whole model on a tiny bias). What is **not** measured is that it helps: the constraint exists to tie together dozens of layers, and the shipped Gravity has 2. It stays available and off until there is a deep model to test it on.

### What is Kimi K3 written in?

The model itself is **not written in any language**: weights are numbers. What gets written is the code that trains and serves it, and Moonshot's public repositories say a fair amount:

| Repository | What it is | Languages (bytes) |
|---|---|---|
| [`MoonshotAI/MoonEP`](https://github.com/MoonshotAI/MoonEP) | expert parallelism with redundant experts (MIT) | **Python 513 kB**, CUDA 25 kB |
| [`kvcache-ai/Mooncake`](https://github.com/kvcache-ai/Mooncake) | their serving platform built around the KV cache | **C++ 29 MB**, Rust 8 MB, Python 5.4 MB, CUDA 0.75 MB, Go, C, Shell |
| [`MoonshotAI/Kimi-Dev`](https://github.com/MoonshotAI/Kimi-Dev) | their code model | **Python 296 kB** |
| [`MoonshotAI/MoBA`](https://github.com/MoonshotAI/MoBA) | block attention for long context | **Python 29 kB** |
| [`MoonshotAI/Kimi-K3`](https://github.com/MoonshotAI/Kimi-K3) | the K3 model card | **no code**: 1.4 MB of documentation |

The usual picture: **Python** for research and the training loop, **CUDA/C++** for the kernels that do the multiplying, **Rust and C++** for the inference engine. K3's code is **not published**, so what is here is written from the technical report, not copied, and checked with finite differences, which is the only honest way to say "this computes the same thing". That is also why Gravity trains in Python (PyTorch on the GPU, where NVIDIA's libraries do the work) and why a C or Rust inference engine is the way to make the Pi faster.

## Layout

```text
gravity/               the package
  model.py             embeddings, loss, sampling, recurrent generation
  k3.py                KDA + LatentMoE + SiTU-GLU + DeepSeek V3 balancing (NumPy, backward by hand)
  hc.py                mHC from DeepSeek V4: residual streams + Sinkhorn
  cuant.py, cuant.c    int8/int4 weights in RAM and integer matmuls in C, like llama.cpp
  torch_train.py       the same model trained with PyTorch: chunked KDA, batched experts
  train.py             pre-training (NumPy or CuPy)
  learn.py             continual learning with a verdict
  evolve.py            self-improvement with a verifier and an exam
  corregir.py          learning from one mistake
  recuerdos.py         memory of the user and «no lo sé»
  tui.py               the full-screen TUI
  repl.py, logo.py     the line CLI
  idioma.py            English or Spanish interface
  modos.py             auto / ask / plan / read-only / bypass
  autopiloto.py        learning and self-improvement without commands
  ui.py                the window, the phone and /api/voice
  tareas.py            reminders and timers
  mcp.py               MCP server and client
  voz.py               voice: Vosk to hear, Piper/espeak/say to speak
  telegram.py          the Telegram bot
  serve.py             HTTP API for other programs
  optim.py, io.py, data.py, eval.py, bench.py, backend.py, sample.py, tokenizer.py
data/seed              2.1 MB: Quijote (public domain) + our own text
data/mixto, data/chat  the mixed corpus and the dialogues
data/examen            the choice exam
scripts/               datasets, translation, exam, Colab, measurements
ejemplos/              templates for ~/.gravity, with placeholders
weights/               the open weights
tests/                 ~200 tests, including numerical gradient checks
notebooks/             Colab + CuPy
```

## Tests

```bash
python -m pytest -q     # ~200 tests in about 15 seconds
```

The ones that matter most:

- **`test_gradients_match_finite_differences`** and **`test_k3_full_model_gradients_match_finite_differences`**: the hand-written backward against numerical derivatives, coordinate by coordinate in float64, including KDA's normalisation, the SiTU gate and the MoE router.
- **`test_attention_is_causal`**: changes future bytes and checks that past logits do not move. If information leaked, the model would train by cheating.
- **`tests/test_torch.py`**: the PyTorch trainer gives the same loss and gradients as NumPy (skipped if torch is not installed).

CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs them on Python 3.10, 3.12 and 3.13 on Ubuntu, and also trains a few steps and runs a `learn` cycle to check the CLI does not break.

## Limitations

- **1,024 bytes of context**, about 200 words. It does not remember a long conversation by itself (the memory file does).
- **No knowledge of the world.** Its corpus is a novel and some sentences of our own; 55 % on the choice exam, near chance.
- **Generation is slow on small hardware in Python**: thousands of bytes per second for the shipped model on a laptop, and 7× slower for a 15.8 M model. The multiplications are already integer C kernels ([int8/int4 weights](#int8-and-int4-weights-like-llamacpp)); moving the whole inference loop out of Python is the remaining fix.
- **Training on the Pi itself is possible but slow.** Better to train on a computer or Colab and copy the `.npz`.
- **Not measured on a physical Raspberry Pi** in this repository; all RAM and speed numbers are from an Apple Silicon laptop.

## Roadmap

- [x] **KDA, K3-style linear attention**: done, the only block of the model
- [x] Expert balancing without an auxiliary loss (DeepSeek V3): imbalance 2.04 → 1.09, same quality
- [x] PyTorch trainer with chunked KDA, checked against NumPy
- [x] Open datasets for conversation and reasoning, Spanish translation, and the choice exam
- [ ] Conversation-focused **0.5 B** model (D=1536, 12 layers, 64 experts top-2) served in **int4** on the Pi (~310 MB), then a Spanish fine-tune; adopt only if it beats the shipped model on the exam
- [x] 1,024 bytes of context with no learned positions (NoPE): better on every prediction benchmark ([`scripts/bench_contexto.py`](scripts/bench_contexto.py))
- [ ] Go to 4 kB of context: KDA's constant state makes it cost no extra RAM
- [x] Inference in C with int8/int4 weights ([`gravity/cuant.c`](gravity/cuant.c), NEON): half the RAM of float32 on the 37 M model at the same quality; the loop around it is still Python
- [ ] mHC (DeepSeek V4) with 8–12 layers: measure whether the Birkhoff constraint changes anything
- [ ] `evolve` with a verifier that checks more than form (coherence with the question)
- [ ] A `learn` with spaced repetition of old material

## Credits

- *Don Quijote* text: Miguel de Cervantes (1605/1615), public domain, via [Project Gutenberg #2000](https://www.gutenberg.org/ebooks/2000). [`data/README.md`](data/README.md) explains what is regenerated and under which licence.
- Datasets: see [Datasets](#datasets) for each source and its licence. Translations by Qwen2.5-7B-Instruct (Apache 2.0).
- Architecture: Kimi K3 (Moonshot AI) for KDA, LatentMoE and SiTU-GLU; DeepSeek V3 for auxiliary-loss-free balancing; DeepSeek V4 for mHC. Nothing here is new except the decision that it should fit on a Pi and be readable end to end.
