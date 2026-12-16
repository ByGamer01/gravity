#!/usr/bin/env bash
# The Colab steps, each in a single cell line:
#
#   !bash scripts/colab.sh perfil            # tok/s for several sizes on this GPU
#   !bash scripts/colab.sh datos             # large dataset (es + en + code)
#   !D=384 L=6 E=16 bash scripts/colab.sh entrenar
#   !bash scripts/colab.sh traducir          # Spanish reasoning data with Qwen2.5-7B (vLLM)
#   !MODULO=gravity.torch_train EXTRA=--bf16 D=768 L=12 bash scripts/colab.sh entrenar
#
# DATOS_ARGS is passed through to dataset_grande.py (e.g. "--razonamiento-mb 300 --mates-mb 200").
#
# If Google Drive is mounted at /content/drive, the dataset and weights are
# stored there and survive a disconnect; otherwise they stay in /content.
set -euo pipefail
cd "$(dirname "$0")/.."
export GRAVITY_BACKEND=${GRAVITY_BACKEND:-cupy}
GUARDA=/content
[ -d /content/drive/MyDrive ] && GUARDA=/content/drive/MyDrive/gravity
mkdir -p "$GUARDA"

case "${1:-}" in
  perfil)
    for c in "128 2 8" "256 4 8" "384 6 16" "512 8 16"; do
      set -- $c
      python scripts/perfil.py --batch "${BATCH:-128}" --d-model "$1" --layers "$2" \
        --expertos "$3" --pasos 2 2>&1 | grep -E 'tok/s|Error' | tail -1
    done ;;
  datos)
    if [ -f "$GUARDA/grande/dialogo.txt" ]; then
      [ "$GUARDA" = /content ] || cp -r "$GUARDA/grande" data/
    else
      python scripts/dataset_grande.py --out data/grande ${DATOS_ARGS:-}
      [ "$GUARDA" = /content ] || cp -r data/grande "$GUARDA/"
    fi
    du -sh data/grande ;;
  traducir)
    pip install -q vllm datasets
    python scripts/traducir.py --out data/grande/traducido-es.txt --smoltalk "${CONVERSACIONES:-40000}"
    [ "$GUARDA" = /content ] || cp data/grande/traducido-es.txt "$GUARDA/grande/" ;;
  entrenar)
    D=${D:-384}; L=${L:-6}; E=${E:-16}
    # data/mixto goes last: its tail is the published model's exam (val 1.832).
    python -m "${MODULO:-gravity.train}" --data data/grande data/mixto ${EXTRA:-} \
      --d-model "$D" --n-layer "$L" --kda-heads $((D / 32)) --kda-dim 32 \
      --moe-experts "$E" --moe-topk 2 --d-latent $((D / 4)) --d-ff-expert $((D / 2)) \
      --d-ff-shared $((2 * D)) --moe-balance 0.01 \
      --ctx "${CTX:-256}" --batch "${BATCH:-128}" --steps "${STEPS:-100000}" \
      --lr "${LR:-0.001}" --warmup 1000 --minutes "${MINUTOS:-0}" \
      --log-every 200 --eval-every "${EVAL:-1000}" --name gravity \
      --out "$GUARDA/gravity-d${D}-l${L}.npz" 2>&1 | tee -a "$GUARDA/entreno-d${D}-l${L}.log" ;;
  *)
    sed -n 2,9p "$0"; exit 2 ;;
esac
