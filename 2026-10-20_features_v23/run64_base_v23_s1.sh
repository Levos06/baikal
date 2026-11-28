#!/usr/bin/env bash
# База L2×N3 + полносвязный на v2.3, второе зерно (seed 1) — чтобы у v2.3 был диапазон, а не одна точка.
# 64/ADA d290, сразу. Протокол тот же, что у зерна 0 на 62.
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
U=GPU-d2907b92-9115-8ee2-e1f0-546bbcf6b6df; TAG=fclast_L2_N3_v23_s1
echo "$(date +%F" "%H:%M) старт $TAG на $U"
CUDA_VISIBLE_DEVICES="$U" python3 train_sn_v23.py --tag "$TAG" --device cuda:0 --workers 2 --epochs 1947 --grad-ckpt \
    --seed 1 --layers 2 --loops 3 --fc last < /dev/null > "out_${TAG}.txt" 2>&1
echo "$(date +%F" "%H:%M) финиш $TAG (код $?)"
