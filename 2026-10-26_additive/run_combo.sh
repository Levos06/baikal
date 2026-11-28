#!/usr/bin/env bash
# Проверка гипотезы «примочки не складываются, а дублируют друг друга».
# Вспомогательная потеря и голова σ по отдельности дали ровно одно и то же: 3.3° -> 1.7°.
# Если вместе дадут те же 1.7°, значит они лечат одну болезнь базы, а не вносят независимые вклады.
# Отдельный файл: run_add.sh сейчас исполняется, править его на ходу нельзя.
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
U=$1; TAG=add_aux_sigma_s0
echo "$(date +%F" "%H:%M) старт $TAG на $U"
CUDA_VISIBLE_DEVICES="$U" python3 train_dir_add.py --tag "$TAG" --outdir "$PWD" \
    --data-dir /home/levos/experiments/data_direction_cut \
    --device cuda:0 --workers 2 --epochs 818 --grad-ckpt --lr 1e-3 --lr-min 1e-5 --clip 1.0 --centered \
    --norm-pen 0.1 --filter fclast_L2_N3 --filter-thr 0.5 --aux-hit 1.0 --nll --phys-edges --seed 0 \
    < /dev/null > "out_${TAG}.txt" 2>&1
echo "$(date +%F" "%H:%M) финиш $TAG (код $?)"
