#!/usr/bin/env bash
# Точка трека как поправка к центру масс, потеря — поперечный промах до истинной прямой.
# База — рецепт мягкого фильтра (2.5° в кате); отличие только в члене с точкой.
# Два веса подряд на 4090, в очередь за прогоном $1.
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while kill -0 "$1" 2>/dev/null; do sleep 60; done; sleep 60
U=GPU-c31602aa-1bd6-c0da-dfad-356eaafd5ecf
for W in 0.3 0.1; do
  TAG=anchor_w${W}_s0
  echo "$(date +%F" "%H:%M) старт $TAG на $U"
  CUDA_VISIBLE_DEVICES="$U" python3 train_dir_anchor.py --tag "$TAG" \
      --outdir /home/levos/experiments/2026-10-25_point_anchor \
      --device cuda:0 --workers 2 --epochs 818 --grad-ckpt --lr 1e-3 --lr-min 1e-5 --clip 1.0 --centered \
      --norm-pen 0.1 --filter fclast_L2_N3 --filter-thr 0.01 --init-from fclast_L2_N3 --aux-hit 1.0 \
      --phys-edges --nll --anchor-weight "$W" --seed 0 < /dev/null > "out_${TAG}.txt" 2>&1
  echo "$(date +%F" "%H:%M) финиш $TAG (код $?)"
done
