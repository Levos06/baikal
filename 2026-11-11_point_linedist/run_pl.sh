#!/usr/bin/env bash
# Прогон 2 из двух, заказанных 11.11: четверной бюджет, обычный косинус, наша сеть с
# направлением, точкой и головой sigma с БЛОКИРОВАННЫМ градиентом, признаки v2.3,
# потеря по точке — РАССТОЯНИЕ МЕЖДУ ПРЯМЫМИ (исправленная формула).
# Вызов: ./run_pl.sh <UUID карты|cpu> <зерно> [smoke]
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DATA=/home/levos/experiments/data_direction_cutnet
INIT=/home/levos/experiments/2026-10-24_direction_v23/checkpoints/best_dir_v23_s0.pt
U=$1; SEED=$2; MODE=${3:-full}
DEV=cuda:0
if [ "$MODE" = "smoke" ]; then
  TAG=smoke_pl_s$SEED
  EXTRA="--epochs 3 --virtual-epoch 6 --val-size 192 --workers 0"
elif [ "$MODE" = "cpusmoke" ]; then
  TAG=cpusmoke_pl_s$SEED
  EXTRA="--epochs 2 --virtual-epoch 3 --val-size 96 --workers 0"
  DEV=cpu
else
  TAG=pl_tr_s$SEED
  EXTRA="--epochs 3272 --workers 2"
fi
echo "$(date +%F" "%H:%M) старт $TAG на $U ($DEV), режим $MODE, добавки [$EXTRA]"
CUDA_VISIBLE_DEVICES="$U" python3 train_dir_pt_ld.py --tag "$TAG" --outdir "$PWD" \
    --data-dir "$DATA" --device "$DEV" --grad-ckpt \
    --lr 1e-3 --lr-min 1e-5 --clip 1.0 --centered --norm-pen 0.1 \
    --filter fclast_L2_N3_v23_s1 --filter-thr 0.5 \
    --aux-hit 1.0 --sig-block --sig-w 1.0 --point-weight 1.0 \
    --init-dir "$INIT" $EXTRA --seed "$SEED" \
    < /dev/null > "out_${TAG}.txt" 2>&1
echo "$(date +%F" "%H:%M) финиш $TAG (код $?)"
