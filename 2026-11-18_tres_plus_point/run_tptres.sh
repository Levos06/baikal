#!/usr/bin/env bash
# Заказ Льва 17.11.2026: «На свободной карте надо tres с головой точки с трехточечной потерей».
# Восполнение дыры, названной им же 17.11: 16.11 Tres стоял на рецепте БЕЗ головы точки.
#
# Побитовая копия пускателя run_tp.sh (прогон tp_tr_s0 = 1.083° / 0.935 м), в которой изменены
# ровно: имя скрипта, теги, папка данных (нужно поле tres), два ключа Tres и этот заголовок.
# Все остальные ключи — те же, до последней цифры, и зерно то же. Карта та же, Ada-7daf.
# Папка данных другая по необходимости: события в ней те же (986 519 / 23 891 и 86 745 039 хитов
# сверены при сборке 16.11), добавлено поле t_res по хиту.
# Вызов: ./run_tp.sh <UUID карты|cpu> <зерно> [smoke|cpusmoke]
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DATA=/home/levos/experiments/data_direction_cutnet_tres
INIT=/home/levos/experiments/2026-10-24_direction_v23/checkpoints/best_dir_v23_s0.pt
U=$1; SEED=$2; MODE=${3:-full}
DEV=cuda:0
if [ "$MODE" = "smoke" ]; then
  TAG=smoke_tptres_s$SEED
  EXTRA="--epochs 3 --virtual-epoch 6 --val-size 192 --workers 0"
elif [ "$MODE" = "cpusmoke" ]; then
  TAG=cpusmoke_tptres_s$SEED
  EXTRA="--epochs 2 --virtual-epoch 3 --val-size 96 --workers 0"
  DEV=cpu
else
  TAG=tptres_s$SEED
  EXTRA="--epochs 3272 --workers 2"
fi
echo "$(date +%F" "%H:%M) старт $TAG на $U ($DEV), режим $MODE, добавки [$EXTRA]"
CUDA_VISIBLE_DEVICES="$U" python3 train_dir_tp_tres.py --tag "$TAG" --outdir "$PWD" \
    --data-dir "$DATA" --device "$DEV" --grad-ckpt \
    --lr 1e-3 --lr-min 1e-5 --clip 1.0 --centered --norm-pen 0.1 \
    --filter fclast_L2_N3_v23_s1 --filter-thr 0.5 \
    --aux-hit 1.0 --sig-block --sig-w 1.0 --point-weight 1.0 \
    --tres-weight 1.0 --tres-tau 10.0 \
    --init-dir "$INIT" $EXTRA --seed "$SEED" \
    < /dev/null > "out_${TAG}.txt" 2>&1
C=$?
echo "$(date +%F" "%H:%M) финиш $TAG (код $C)"
