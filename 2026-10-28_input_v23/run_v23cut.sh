#!/usr/bin/env bash
# Признаки v2.3 на сегодняшнем рецепте (aux + σ, кат-шарды, фильтр 0.5) — ось входа.
# Вызов: ./run_v23cut.sh <UUID карты> <зерно>.  Ожидания чужого прогона тут нет: карта берётся свободной.
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
U=$1; SEED=$2
TAG=v23cut_s${SEED}
echo "$(date +%F" "%H:%M) старт $TAG на $U"
CUDA_VISIBLE_DEVICES="$U" python3 train_dir_v23cut.py --tag "$TAG" --outdir "$PWD" \
    --data-dir /home/levos/experiments/data_direction_cut \
    --device cuda:0 --workers 2 --epochs 818 --grad-ckpt --lr 1e-3 --lr-min 1e-5 --clip 1.0 --centered \
    --norm-pen 0.1 --filter fclast_L2_N3_v23_s1 --filter-thr 0.5 --aux-hit 1.0 --nll --seed "$SEED" \
    < /dev/null > "out_${TAG}.txt" 2>&1
echo "$(date +%F" "%H:%M) финиш $TAG (код $?)"
