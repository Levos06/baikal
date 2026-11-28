#!/usr/bin/env bash
# Направление на признаках v2.3 — перегон основного рецепта на основной набор признаков.
# Рецепт тот же, что у dir_softfilter_s0 (2.5° в кате на v1), отличия только вынужденные:
# признаки v2.3, а фильтр и стартовые веса — от базы v2.3, а не от базы на v1.
# Флага --phys-edges больше нет: в v2.3 признаки ребра физические сами по себе.
# Ставится в очередь на 4090 вторым зерном (правило «3 против 3» требует больше одного).
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# второе зерно: карта освободилась сразу после первого прогона
U=GPU-c31602aa-1bd6-c0da-dfad-356eaafd5ecf; TAG=dir_v23_s1
echo "$(date +%F" "%H:%M) старт $TAG на $U"
CUDA_VISIBLE_DEVICES="$U" python3 train_dir_v23.py --tag "$TAG" --outdir /home/levos/experiments/2026-10-24_direction_v23 \
    --device cuda:0 --workers 2 --epochs 818 --grad-ckpt --lr 1e-3 --lr-min 1e-5 --clip 1.0 --centered \
    --norm-pen 0.1 --filter fclast_L2_N3_v23_s0 --filter-thr 0.01 --init-from fclast_L2_N3_v23_s0 \
    --aux-hit 1.0 --nll --seed 1 < /dev/null > "out_${TAG}.txt" 2>&1
echo "$(date +%F" "%H:%M) финиш $TAG (код $?)"
