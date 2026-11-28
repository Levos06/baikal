#!/usr/bin/env bash
# Точка трека в основной потере, исправленная формула расстояния между прямыми.
# Вызов: ./run_r0_fix.sh <UUID карты> <PID, за которым встать; 0 — сразу> <вес точки> <зерно>
# Ожидание сделано по /proc, а не сигналом процессу: сигналов чужим прогонам не посылаем вовсе.
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
U=$1; WAIT=$2; W=$3; SEED=$4
if [ "$WAIT" != "0" ]; then
  while [ -d "/proc/$WAIT" ]; do sleep 60; done
  sleep 60
fi
TAG=r0fix_w${W}_s${SEED}
echo "$(date +%F" "%H:%M) старт $TAG на $U"
CUDA_VISIBLE_DEVICES="$U" python3 train_dir_r0_fix.py --tag "$TAG" --outdir "$PWD" \
    --device cuda:0 --workers 2 --epochs 818 --grad-ckpt --lr 1e-3 --lr-min 1e-5 --clip 1.0 --centered \
    --norm-pen 0.1 --filter fclast_L2_N3 --filter-thr 0.5 --aux-hit 1.0 --nll --phys-edges \
    --r0-weight "$W" --seed "$SEED" < /dev/null > "out_${TAG}.txt" 2>&1
echo "$(date +%F" "%H:%M) финиш $TAG (код $?)"
