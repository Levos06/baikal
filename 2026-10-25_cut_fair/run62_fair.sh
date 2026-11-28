#!/usr/bin/env bash
# Честный кат: всё как у dir_cut_filter_scratch_s0, но кат проверяется по истине ДО сборки батча,
# поэтому батч полный (48 событий), а не обрезанный катом до ~8. Вопрос Ивана Вячеславовича 25.10:
# «не получается ли просто, что данных с ката 8-2 мало для обучения?»
# Ставится в очередь на 4090 за прогоном $1.
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while kill -0 "$1" 2>/dev/null; do sleep 60; done; sleep 60
U=GPU-c31602aa-1bd6-c0da-dfad-356eaafd5ecf; TAG=dir_cut_true_filter_s0
echo "$(date +%F" "%H:%M) старт $TAG на $U"
CUDA_VISIBLE_DEVICES="$U" python3 train_dir_fair.py --tag "$TAG" --outdir /home/levos/experiments/2026-10-25_cut_fair \
    --device cuda:0 --workers 2 --epochs 818 --grad-ckpt --lr 1e-3 --lr-min 1e-5 --clip 1.0 --centered \
    --norm-pen 0.1 --cut-true --filter fclast_L2_N3 --filter-thr 0.5 --phys-edges --seed 0 \
    < /dev/null > "out_${TAG}.txt" 2>&1
echo "$(date +%F" "%H:%M) финиш $TAG (код $?)"
