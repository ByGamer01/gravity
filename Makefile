PY ?= python3
WEIGHTS ?= weights/gravity.npz

.PHONY: help install test train train-moe train-k3 train-k3-chat train-chat sample chat eval learn evolve serve bench info clean

help:
	@echo "make install   dependencias (numpy y pytest)"
	@echo "make test      tests + comprobación numérica de gradientes"
	@echo "make train     entrenar desde cero (~30 min en un portátil)"
	@echo "make train-moe igual pero con mezcla de expertos (estilo Kimi K3)"
	@echo "make train-k3  la arquitectura de Kimi K3: KDA + LatentMoE + SiTU-GLU"
	@echo "make train-chat continuar el modelo base con data/chat (conversación)"
	@echo "make sample    hablar con el modelo"
	@echo "make eval      bits por byte del checkpoint"
	@echo "make learn     aprender texto de data/mis-notas/"
	@echo "make evolve    mejorarse solo: escribe, se filtra y se examina"
	@echo "make serve     servirlo por HTTP a otras IAs (localhost:8000)"
	@echo "make bench     velocidad y memoria"
	@echo "make info      qué hay dentro del checkpoint"

install:
	$(PY) -m pip install --upgrade numpy pytest

test:
	$(PY) -m pytest -q

train:
	$(PY) -m gravity train --data data/seed --steps 15000 --batch 24 \
		--d-model 128 --d-ff 512 --n-layer 3 --n-head 4 --ctx 128 \
		--lr 6e-3 --warmup 150 --eval-every 500 --log-every 250 \
		--out $(WEIGHTS) --name gravity

train-moe:
	$(PY) -m gravity train --data data/seed --steps 15000 --batch 24 \
		--ctx 128 --d-model 128 --d-ff 512 --n-layer 3 --n-head 4 \
		--moe-experts 8 --moe-topk 2 --d-latent 48 \
		--d-ff-expert 96 --d-ff-shared 256 \
		--lr 6e-3 --warmup 150 --eval-every 500 --log-every 250 \
		--out weights/gravity-moe.npz --name gravity-moe

train-k3:
	$(PY) -m gravity train --arch k3 --data data/seed --steps 6000 --batch 24 \
		--ctx 128 --d-model 128 --n-layer 2 --n-head 4 --d-ff 512 \
		--kda-heads 4 --kda-dim 32 --moe-experts 8 --moe-topk 2 --d-latent 48 \
		--d-ff-expert 96 --d-ff-shared 256 \
		--lr 6e-3 --warmup 150 --eval-every 500 --log-every 250 \
		--out weights/gravity-kda.npz --name gravity-kda

train-k3-chat:
	$(PY) -m gravity train --resume weights/gravity-kda.npz --data data/chat \
		--steps 1200 --batch 24 --ctx 128 --lr 3e-3 --warmup 50 \
		--eval-every 200 --log-every 200 --val-bytes 8192 \
		--out weights/gravity-kda-chat.npz --name gravity-kda-chat

train-chat:
	$(PY) -m gravity train --resume $(WEIGHTS) --data data/chat \
		--steps 1200 --batch 24 --ctx 128 --lr 3e-3 --warmup 50 \
		--eval-every 200 --log-every 200 --val-bytes 8192 \
		--out weights/gravity-chat.npz --name gravity-chat

chat:
	$(PY) -m gravity --chat --weights weights/gravity-chat.npz

sample:
	$(PY) -m gravity "Hola, Gravity." --weights $(WEIGHTS) --max-tokens 200

eval:
	$(PY) -m gravity eval --weights $(WEIGHTS) --data data/seed

learn:
	$(PY) -m gravity learn --weights $(WEIGHTS) --data data/mis-notas --steps 300

evolve:
	$(PY) -m gravity evolve --weights weights/gravity-chat.npz --rounds 2 \
		--out weights/gravity-chat-v2.npz

serve:
	$(PY) -m gravity serve --weights $(WEIGHTS) --aprender --vigilar data/mis-notas

bench:
	$(PY) -m gravity bench --weights $(WEIGHTS)

info:
	$(PY) -m gravity info --weights $(WEIGHTS)

clean:
	rm -rf .pytest_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
