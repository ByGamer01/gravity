# Gravity — model card

A tiny Spanish language model, trained from scratch with [`gravity`](../README.md). **The model is called Gravity**; file suffixes (`-chat`, `-moe`, `-kda`) say what was done to that checkpoint, they are not different models.

| | |
|---|---|
| Parameters | **644,224** |
| Architecture | Decoder-only Transformer (GPT), pre-norm, GELU, head tied to the embeddings |
| Layers / heads | 3 / 4 |
| `d_model` / `d_ff` | 128 / 512 |
| Context | 1024 bytes, no learned positions (NoPE); the previous one, 128 bytes with positions, is kept as `gravity-pos128.npz` |
| Vocabulary | 256 (bytes, no tokenizer) |
| Weights | `gravity.npz`, int8 with per-tensor scale, **588 kB** |
| Training | 15,000 steps × 24 sequences × 128 bytes = **46.1 M tokens** (21 passes over 2.1 MB of text) |
| Training time | **29.8 min** on an Apple Silicon laptop (CPU, NumPy) |
| Validation loss | 1.195 → **1.725 bits/byte** |
| Per-byte perplexity | ≈ 3.3 |
| Inference RAM | **≈ 54 MB** peak |
| Speed | ≈ 2,600 bytes/s on a laptop CPU, machine otherwise idle (≈ 0.4 ms per byte) |

## Data

- `data/seed/quijote.txt`: *Don Quijote de la Mancha*, Cervantes (public domain), 2.1 MB.
- `data/seed/moderno.txt`: 3.9 kB of original text in modern Spanish, written to give the model a voice.

Validation: the last 131,072 bytes of the corpus, never seen during training.

## What it is for

Writing Spanish in the voice of those two texts, and serving as a reproducible test bench: train, evaluate, learn new text and measure. It does not answer questions or know facts about the world.

## How to load it

```bash
python -m gravity "En un lugar de la Mancha" --weights weights/gravity.npz --max-tokens 200
```

```python
from gravity.io import load
from gravity import model as M
from gravity.tokenizer import encode, decode

params, cfg, meta = load("weights/gravity.npz")
text = decode(M.sample(params, cfg, encode("Hola"), max_new_tokens=120, seed=1)[0])
```

## The same Gravity, conversing

`gravity-chat.npz` is the same model continued only on `data/chat` (118
question/answer pairs, 1,200 steps, 0.08 bits/byte). It answers those pairs
from memory and does not generalise beyond them. Use it with `--chat`:

```bash
python -m gravity --chat "quién eres" --weights weights/gravity-chat.npz
```

## The same Gravity, with a mixture of experts

`gravity-moe.npz` is the same network with the latent mixture of experts inspired by Kimi K3 (8 experts, top-2, latent 48, shared expert at 256):

| | dense | MoE |
|---|---|---|
| Parameters | 644,224 | 711,952 |
| Size on disk | 519 kB | 640 kB |
| Validation | **1.725 bits/byte** | 1.743 bits/byte |
| Generation (Mac, CPU) | **932 bytes/s** | 716 bytes/s |

With 15,000 steps each, the dense version is better and smaller. The MoE stays in the repo as a test bench for the idea, not as a recommendation.

## The same Gravity, with Kimi K3 attention (KDA)

`gravity-kda.npz` is Gravity with the KDA block and the latent MoE with SiTU-GLU: a fixed recurrent state instead of softmax attention, no KV cache. `gravity-kda-chat.npz` is that same model continued on `data/chat`, and `gravity-kda-chat-v2.npz` is the result of running `evolve` on it.

| | dense | KDA (K3) |
|---|---|---|
| Parameters | 644,224 | 660,712 |
| Size on disk | 519 kB | 590 kB |
| Validation (18.4 M-byte budget) | 1.789 bits/byte | **1.781 bits/byte** |
| Training on those 18.4 M bytes | 7.5 min | 27.9 min |
| Generation (Mac, CPU) | ≈ 2,600 bytes/s | ≈ 650–780 bytes/s |

At this size the half-percent gain in validation does not pay for the cost; what KDA brings is long context with constant state, and Gravity's context at the time was 128 bytes. Details in the [main README](../README.md#gravity-with-the-kimi-k3-architecture-piece-by-piece).

## The same Gravity, fine-tuned on replies only (`--sft`)

`gravity-sft.npz` comes from an A/B test of `train --sft`, which removes the loss on the user's turn so only Gravity's replies and plain prose train. Two KDA (K3) + MoE models, 2 layers, `d_model` 128, context 128, NoPE, 660,728 parameters, were trained from scratch for 2,500 steps × 16 × 128 bytes (22.3 min each) on the Quijote, `moderno.txt` and 94 of the 118 conversations; the other 24 were held out. This is the `--sft` side.

| | without `--sft` | `--sft` (this file) |
|---|---|---|
| Quijote validation | 1.983 bits/byte | 1.992 bits/byte |
| Replies, 24 held-out conversations | 3.715 bits/byte | **3.185 bits/byte** |
| Choice exam (40 questions) | **60 %** | 45 % |

Replies to unseen conversations improve by 14 %. The exam drop is a single seed on 40 questions and may be noise. It is a test checkpoint, not the default.

```bash
python -m gravity --chat "buenas tardes" --weights weights/gravity-sft.npz
```

## The large Gravity, partly trained

`gravity-d512.npz` is a checkpoint of the large Gravity, trained on a Colab T4 with about 1.2 GB of open text: Spanish and English Wikipedia, Cosmopedia, SmolTalk, GSM8K, FineMath, code dialogues, OpenAssistant and Aya. **It is not finished**: training stopped at step 12,000 of a planned 56,000 when the Colab session was lost. It does not yet write meaningful sentences; it is here to try out and to resume training from. The default model is still `gravity.npz`.

| | default | large (step 12,000) |
|---|---|---|
| Parameters | 775,400 | **37,259,008** |
| Architecture | KDA (K3) + MoE, 2 layers, `d_model` 128 | KDA (K3) + MoE with 16 experts (top-2), 8 layers, `d_model` 512 |
| Context | 1024 bytes | 512 bytes |
| Size on disk (int8) | 588 kB | 31 MB |
| Seen during training | — | 147 M bytes of a 1.2 GB corpus |
| Validation | — | 2.039 bits/byte (on its own mixed corpus, not comparable with the figures above) |
| Peak RAM (Mac, CPU) | 44 MB | 383 MB |
| Generation (Mac, CPU) | ≈ 1,000 bytes/s | ≈ 107 bytes/s |

```bash
python -m gravity --weights weights/gravity-d512.npz --max-tokens 120 "<usuario> hola
<gravity>"
```

## Licence

MIT, same as the code. You may use, copy, modify and retrain it; credit to Shacortes and ByGamer01 is appreciated.
