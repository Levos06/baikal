#!/usr/bin/env bash
# Контроль шага 2: тот же причинный канал, но граф по случайному направлению. 62/4080, сразу.
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
U=GPU-c62af6ba-5110-f7e1-c117-90bae7bf2ea9; TAG=dir_causal_rand_s0
echo "$(date +%F" "%H:%M) старт $TAG на $U"
CUDA_VISIBLE_DEVICES="$U" python3 train_dir_causal.py --tag "$TAG" --outdir /home/levos/experiments/2026-10-22_causal_graph \
    --device cuda:0 --workers 2 --epochs 818 --grad-ckpt --lr 1e-3 --lr-min 1e-5 --clip 1.0 --centered --norm-pen 0.1 \
    --filter fclast_L2_N3 --filter-thr 0.01 --init-from fclast_L2_N3 --aux-hit 1.0 --phys-edges --nll \
    --causal rand --seed 0 < /dev/null > "out_${TAG}.txt" 2>&1
echo "$(date +%F" "%H:%M) финиш $TAG (код $?)"
