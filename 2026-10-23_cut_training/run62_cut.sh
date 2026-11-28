#!/usr/bin/env bash
# Проверка Ивана Вячеславовича (23.10): учится ли сеть направления С НУЛЯ на событиях ката 8:2.
# Без старта с чужих весов, без фильтра, без aux и σ — только угловая потеря. 62/4090.
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
U=GPU-c31602aa-1bd6-c0da-dfad-356eaafd5ecf; TAG=dir_cut_scratch_s0
echo "$(date +%F" "%H:%M) старт $TAG на $U"
CUDA_VISIBLE_DEVICES="$U" python3 train_dir_cut.py --tag "$TAG" --outdir /home/levos/experiments/2026-10-23_cut_training \
    --device cuda:0 --workers 2 --epochs 818 --grad-ckpt --lr 1e-3 --lr-min 1e-5 --clip 1.0 --centered \
    --norm-pen 0.1 --cut --seed 0 < /dev/null > "out_${TAG}.txt" 2>&1
echo "$(date +%F" "%H:%M) финиш $TAG (код $?)"
