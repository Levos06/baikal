#!/usr/bin/env bash
# Блокировка градиента σ на кодировщик (поручение Ивана Вячеславовича 23.10) — на освободившейся 4090.
# Рецепт тот же, что у мягкого фильтра, отличие только во флаге; контроль — уже посчитанный dir_softfilter_s0 (2.5° в кате).
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
U=GPU-c31602aa-1bd6-c0da-dfad-356eaafd5ecf; TAG=dir_detach_sigma_s0
echo "$(date +%F" "%H:%M) старт $TAG на $U"
CUDA_VISIBLE_DEVICES="$U" python3 train_dir_detach.py --tag "$TAG" --outdir /home/levos/experiments/2026-10-24_sigma_detach \
    --device cuda:0 --workers 2 --epochs 818 --grad-ckpt --lr 1e-3 --lr-min 1e-5 --clip 1.0 --centered --norm-pen 0.1 \
    --filter fclast_L2_N3 --filter-thr 0.01 --init-from fclast_L2_N3 --aux-hit 1.0 --phys-edges --nll \
    --detach-sigma --seed 0 < /dev/null > "out_${TAG}.txt" 2>&1
echo "$(date +%F" "%H:%M) финиш $TAG (код $?)"
