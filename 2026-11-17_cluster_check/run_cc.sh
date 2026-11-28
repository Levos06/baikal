#!/usr/bin/env bash
# ПОВТОР прогона tp_tr_s0 (14.11) на ДРУГОМ кластере тем же зерном. Заказ Льва 17.11.2026:
# «Да, ставь, чтобы карта не стояла» — после моего предложения занять освободившуюся 62 не вторым
# зерном трёхточки (оно смешало бы зерно с кластером), а точным повтором того же зерна, чтобы
# измерить отдельно разницу между кластерами.
#
# Скрипт обучения — ПОБИТОВАЯ КОПИЯ train_dir_tp_k3.py (md5 365fd90e293bd666e07a8f53ba4eb49e),
# ни одной правки. Этот пускатель — копия run_tp.sh, в которой изменены ровно три вещи: тег,
# этот заголовок и подстановка в строке финиша (из-за неё `$?` всегда печатался нулём, разбор 16.11).
# Ключи, данные, фильтр, перенос, зерно — те же до символа.
# Вызов: ./run_cc.sh <UUID карты|cpu> <зерно> [smoke|cpusmoke]
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DATA=/home/levos/experiments/data_direction_cutnet
INIT=/home/levos/experiments/2026-10-24_direction_v23/checkpoints/best_dir_v23_s0.pt
U=$1; SEED=$2; MODE=${3:-full}
DEV=cuda:0
if [ "$MODE" = "smoke" ]; then
  TAG=smoke_cc_s$SEED
  EXTRA="--epochs 3 --virtual-epoch 6 --val-size 192 --workers 0"
elif [ "$MODE" = "cpusmoke" ]; then
  TAG=cpusmoke_cc_s$SEED
  EXTRA="--epochs 2 --virtual-epoch 3 --val-size 96 --workers 0"
  DEV=cpu
else
  TAG=cc_s$SEED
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
