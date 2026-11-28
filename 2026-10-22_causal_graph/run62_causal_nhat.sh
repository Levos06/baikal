#!/usr/bin/env bash
# Шаг 2: петля с перестройкой графа причинности по оценке сети. 62/4090 после процесса $1 (база v2.3).
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while kill -0 "$1" 2>/dev/null; do sleep 60; done; sleep 90
U=GPU-c31602aa-1bd6-c0da-dfad-356eaafd5ecf; TAG=dir_causal_nhat_s0
echo "$(date +%F" "%H:%M) старт $TAG на $U"
CUDA_VISIBLE_DEVICES="$U" python3 train_dir_causal.py --tag "$TAG" --outdir /home/levos/experiments/2026-10-22_causal_graph \
    --device cuda:0 --workers 2 --epochs 818 --grad-ckpt --lr 1e-3 --lr-min 1e-5 --clip 1.0 --centered --norm-pen 0.1 \
    --filter fclast_L2_N3 --filter-thr 0.01 --init-from fclast_L2_N3 --aux-hit 1.0 --phys-edges --nll \
    --causal nhat --seed 0 < /dev/null > "out_${TAG}.txt" 2>&1
echo "$(date +%F" "%H:%M) финиш $TAG (код $?)"
