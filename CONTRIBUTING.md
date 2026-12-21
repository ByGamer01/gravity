# Contributing compute and data

Gravity learns from conversations written by larger models and is trained on rented GPUs. If you
have spare quota on an AI service or a GPU, you can help without touching the code.

**Use only your own accounts and keys.** Never commit credentials, `.env` files, SSH keys or
generated text. Generated conversations are shared privately with the maintainer, not through
the repository.

## Setup

```bash
git clone https://github.com/ByGamer01/gravity.git
cd gravity
pip install -e ".[torch]"
```

## 1. Write conversations with Mistral Vibe

Install the `vibe` CLI and sign in with your own account. Then:

```bash
python scripts/conversar.py --ai vibe --model mistral-5-0-flash --thinking max \
  --calls 100000 --per-call 15 --threads 12 --out ~/gravity-data/vibe.txt
```

- `--model zai-glm-5-3` uses GLM 5.3 instead.
- Lower `--threads` if the service starts refusing requests.
- It stops by itself when your quota runs out; what was written is kept.

## 2. Write conversations with Antigravity

Install the `agy` CLI and sign in with your own account. Then:

```bash
python scripts/conversar.py --ai agy --calls 3000 --threads 4 --out ~/gravity-data/agy.txt
```

Keep `--out` outside the repository. When done, compress the file (`gzip`) and send it to the
maintainer through a private link (Drive or similar). Duplicates are removed before training.

## 3. Lend a GPU

`gravity/torch_train.py` trains on one GPU, so a second machine cannot join a run in progress.
It helps with the next run instead: continuing a checkpoint on new conversations, or testing
quantization while the main run keeps going. Coordinate first in an issue to get the checkpoint
(about 2 GB) and the data.

The 0.5B configuration (496,900,352 parameters):

```bash
python -m gravity.torch_train --data data/grande data/generado data/mixto --bf16 --compile \
  --d-model 1024 --n-layer 16 --kda-heads 32 --kda-dim 32 --moe-experts 48 --moe-topk 2 \
  --d-latent 256 --d-ff-expert 512 --d-ff-shared 2048 --moe-balance 0.01 \
  --ctx 256 --batch 16 --steps 80000 --lr 3e-4 --warmup 1000 \
  --log-every 200 --eval-every 1000 --name gravity --out gravity-05b.npz
```

- Add `--resume <checkpoint.npz>` to continue from a checkpoint.
- Batch size by GPU: 16 fits on an L4 (24 GB); on an A100 or H100 try 32 and drop to 16 if it
  runs out of memory. On a T4 use `--fp16` instead of `--bf16` and batch 8.
- `data/grande` is built with `python scripts/dataset_grande.py --out data/grande`;
  `data/generado` is the shared conversations, which you get from the maintainer.
- On Colab, the [Colab CLI](https://pypi.org/project/google-colab-cli/) steps in the README run
  the same commands from a terminal. A session spends compute units while it exists: stop it
  when done.
