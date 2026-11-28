#!/usr/bin/env bash
# ВТОРОЕ ЗЕРНО прогона tp_tr (14.11). Заказ Льва 18.11.2026: «Запускай, что считаешь нужным» —
# после моего предложения отдать освободившуюся 62 не перезапуску сверки стендов, а второму зерну:
# число 1.083° (голова точки + трёхточечная потеря) держится на ОДНОМ зерне, и это сейчас самое
# слабое место главы направления.
#
# Скрипт обучения — ПОБИТОВАЯ КОПИЯ train_dir_tp_k3.py (md5 365fd90e293bd666e07a8f53ba4eb49e),
# ни одной правки. Этот пускатель — копия run_cc.sh, в которой изменены ровно две вещи: тег и
# этот заголовок. Ключи, данные, фильтр, перенос — те же до символа; отличается только зерно,
# и оно задаётся не правкой кода, а вторым доводом командной строки.
# Вызов: ./run_tp2.sh <UUID карты|cpu> <зерно> [smoke|cpusmoke]
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DATA=/home/levos/experiments/data_direction_cutnet
INIT=/home/levos/experiments/2026-10-24_direction_v23/checkpoints/best_dir_v23_s0.pt
U=$1; SEED=$2; MODE=${3:-full}
DEV=cuda:0
if [ "$MODE" = "smoke" ]; then
  TAG=smoke_tp2_s$SEED
  EXTRA="--epochs 3 --virtual-epoch 6 --val-size 192 --workers 0"
elif [ "$MODE" = "cpusmoke" ]; then
  TAG=cpusmoke_tp2_s$SEED
  EXTRA="--epochs 2 --virtual-epoch 3 --val-size 96 --workers 0"
  DEV=cpu
else
  TAG=tp_tr2_s$SEED
  EXTRA="--epochs 3272 --workers 2"
fi
echo "$(date +%F" "%H:%M) старт $TAG на $U ($DEV), режим $MODE, добавки [$EXTRA]"
CUDA_VISIBLE_DEVICES="$U" python3 train_dir_tp_k3.py --tag "$TAG" --outdir "$PWD" \
    --data-dir "$DATA" --device "$DEV" --grad-ckpt \
    --lr 1e-3 --lr-min 1e-5 --clip 1.0 --centered --norm-pen 0.1 \
    --filter fclast_L2_N3_v23_s1 --filter-thr 0.5 \
    --aux-hit 1.0 --sig-block --sig-w 1.0 --point-weight 1.0 \
    --init-dir "$INIT" $EXTRA --seed "$SEED" \
    < /dev/null > "out_${TAG}.txt" 2>&1
C=$?
# 16.11: подстановка команды выполняется РАНЬШЕ раскрытия $? и обнуляет его, поэтому код
# сохраняется в переменную ДО вызова date. Проверено: bash -c 'false; echo "$(date) $?"' даёт 0.
echo "$(date +%F" "%H:%M) финиш $TAG (код $C)"
