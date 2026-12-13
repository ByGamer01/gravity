PY ?= python3
WEIGHTS ?= weights/gravity.npz

.PHONY: help install test train sample chat ui plano eval learn evolve serve bench info clean

help:
	@echo "make install   dependencias (numpy y pytest)"
	@echo "make test      tests + comprobación numérica de gradientes"
	@echo "make train     entrenar Gravity desde cero (~28 min en un portátil)"
	@echo "make sample    hablar con el modelo"
	@echo "make chat      abrir la CLI (hablar, /aprender, /corregir)"
	@echo "make ui        abrir la interfaz gráfica en el navegador"
	@echo "make plano     sesión sin pantalla (Raspberry, SSH)"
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

# Un solo modelo: KDA + latent MoE + SiTU-GLU (el bloque de Kimi K3).
train:
	$(PY) -m gravity train --data data/seed --steps 6000 --batch 24 \
		--ctx 128 --d-model 128 --n-layer 2 --n-head 4 --d-ff 512 \
		--moe-experts 8 --moe-topk 2 --d-latent 48 \
		--d-ff-expert 96 --d-ff-shared 256 \
		--lr 6e-3 --warmup 150 --eval-every 500 --log-every 250 \
		--out $(WEIGHTS) --name gravity

sample:
	$(PY) -m gravity "Hola, Gravity." --weights $(WEIGHTS) --max-tokens 200

chat:
	$(PY) -m gravity --weights $(WEIGHTS)

ui:
	$(PY) -m gravity ui --weights $(WEIGHTS)

plano:
	$(PY) -m gravity -p --weights $(WEIGHTS)

eval:
	$(PY) -m gravity eval --weights $(WEIGHTS) --data data/seed

learn:
	$(PY) -m gravity learn --weights $(WEIGHTS) --data data/mis-notas --steps 300

evolve:
	$(PY) -m gravity evolve --weights $(WEIGHTS) --rounds 2 \
		--out weights/gravity-v2.npz

serve:
	$(PY) -m gravity serve --weights $(WEIGHTS) --aprender --vigilar data/mis-notas

bench:
	$(PY) -m gravity bench --weights $(WEIGHTS)

info:
	$(PY) -m gravity info --weights $(WEIGHTS)

clean:
	rm -rf .pytest_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
