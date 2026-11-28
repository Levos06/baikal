#!/usr/bin/env bash
# Второй член потери (поручение Ивана Вячеславовича): три значения коэффициента подряд на 62/4080
# после прогона $1. Рецепт — лучший на сегодня (мягкий фильтр), отличие только в --r0-weight.
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while kill -0 "$1" 2>/dev/null; do sleep 60; done; sleep 60
U=GPU-c62af6ba-5110-f7e1-c117-90bae7bf2ea9
for W in 0.3 1.0 3.0; do
  TAG=dir_r0_w${W}_s0
  echo "$(date +%F" "%H:%M) старт $TAG на $U"
  CUDA_VISIBLE_DEVICES="$U" python3 train_dir_r0.py --tag "$TAG" --outdir /home/levos/experiments/2026-10-24_r0_loss \
      --device cuda:0 --workers 2 --epochs 818 --grad-ckpt --lr 1e-3 --lr-min 1e-5 --clip 1.0 --centered \
      --norm-pen 0.1 --filter fclast_L2_N3 --filter-thr 0.01 --init-from fclast_L2_N3 --aux-hit 1.0 \
      --phys-edges --nll --r0-weight $W --seed 0 < /dev/null > "out_${TAG}.txt" 2>&1
  echo "$(date +%F" "%H:%M) финиш $TAG (код $?)"
done
