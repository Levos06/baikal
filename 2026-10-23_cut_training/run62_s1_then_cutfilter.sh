#!/usr/bin/env bash
# 62/4080: сначала оценка второго зерна базы v2.3 на стратифицированном test (6 минут),
# сразу за ней — четвёртая клетка таблицы «кат × фильтр»: сеть с нуля, кат 8:2 И фильтр.
# Карта 0 (4090) занята задачей Ивана Вячеславовича — не трогаем.
U=GPU-c62af6ba-5110-f7e1-c117-90bae7bf2ea9
cd /home/levos/experiments/2026-10-20_features_v23 || exit 1
echo "$(date +%F" "%H:%M) старт оценки fclast_L2_N3_v23_s1"
CUDA_VISIBLE_DEVICES="$U" EVAL_DEV=cuda:0 python3 eval_v23_strat.py fclast_L2_N3_v23_s0 fclast_L2_N3_v23_s1 \
    < /dev/null > eval_v23_s1.out 2>&1
echo "$(date +%F" "%H:%M) финиш оценки (код $?)"
cd /home/levos/experiments/2026-10-23_cut_training || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
TAG=dir_cut_filter_scratch_s0
echo "$(date +%F" "%H:%M) старт $TAG на $U"
CUDA_VISIBLE_DEVICES="$U" python3 train_dir_cut.py --tag "$TAG" --outdir /home/levos/experiments/2026-10-23_cut_training \
    --device cuda:0 --workers 2 --epochs 818 --grad-ckpt --lr 1e-3 --lr-min 1e-5 --clip 1.0 --centered \
    --norm-pen 0.1 --cut --filter fclast_L2_N3 --filter-thr 0.5 --phys-edges --seed 0 \
    < /dev/null > "out_${TAG}.txt" 2>&1
echo "$(date +%F" "%H:%M) финиш $TAG (код $?)"
