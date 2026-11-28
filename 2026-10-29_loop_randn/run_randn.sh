#!/bin/bash
# Обучение со случайным числом проходов петли на v2.3, режим переноса. Критерий — в NOTES.md.
# Аргументы: <UUID карты> <зерно> [PID, после которого стартовать]
U=$1; SEED=$2; WAIT=${3:-0}
if [ "$WAIT" != "0" ]; then
  while [ -d "/proc/$WAIT" ]; do sleep 60; done
  sleep 60
fi
TAG=randn_m6_s${SEED}
CUDA_VISIBLE_DEVICES="$U" python3 train_dir_randn.py --tag "$TAG" \
    --outdir "$PWD" --data-dir /home/levos/experiments/data_direction_cut \
    --init-dir /home/levos/experiments/2026-10-24_direction_v23/checkpoints/best_dir_v23_s0.pt \
    --epochs 818 --grad-ckpt --lr 1e-3 --lr-min 1e-5 --clip 1.0 --centered --norm-pen 0.1 \
    --filter fclast_L2_N3_v23_s1 --filter-thr 0.5 --aux-hit 1.0 --nll --max-loops 6 --seed "$SEED" \
    < /dev/null > "out_${TAG}.txt" 2>&1
