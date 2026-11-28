#!/usr/bin/env bash
# Шаг 3 проверки v2.3: база L2×N3 + полносвязный, одно зерно (0), 62/4090 после fclast_L3_N3_v2_s0 ($1 — PID python).
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while kill -0 "$1" 2>/dev/null; do sleep 60; done; sleep 90
U=GPU-c31602aa-1bd6-c0da-dfad-356eaafd5ecf; TAG=fclast_L2_N3_v23_s0
echo "$(date +%F" "%H:%M) старт $TAG на $U"
CUDA_VISIBLE_DEVICES="$U" python3 train_sn_v23.py --tag "$TAG" --device cuda:0 --workers 2 --epochs 1947 --grad-ckpt \
    --seed 0 --layers 2 --loops 3 --fc last < /dev/null > "out_${TAG}.txt" 2>&1
echo "$(date +%F" "%H:%M) финиш $TAG (код $?)"
