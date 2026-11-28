#!/usr/bin/env bash
# Заказ Льва 16.11.2026, дословно: «запусти ещё прогон аналогичный трёхточке, но с 10 точками».
#
# Побитовая копия пускателя run_tp.sh от 14.11, в которой изменены ровно четыре вещи: имя скрипта,
# тег прогона, этот заголовок и снятие кода возврата ДО echo (см. ниже). Все ключи — те же: четверной бюджет (3272 эпохи), косинус,
# признаки v2.3, голова σ с блокированным градиентом, вес точки 1, тот же фильтр, тот же перенос,
# то же зерно. Отличие от 11.11 живёт ВНУТРИ скрипта и состоит в одной строке потери.
# Вызов: ./run_tp10.sh <UUID карты|cpu> <зерно> [smoke|cpusmoke]
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DATA=/home/levos/experiments/data_direction_cutnet
INIT=/home/levos/experiments/2026-10-24_direction_v23/checkpoints/best_dir_v23_s0.pt
U=$1; SEED=$2; MODE=${3:-full}
DEV=cuda:0
if [ "$MODE" = "smoke" ]; then
  TAG=smoke_tp10_s$SEED
  EXTRA="--epochs 3 --virtual-epoch 6 --val-size 192 --workers 0"
elif [ "$MODE" = "cpusmoke" ]; then
  TAG=cpusmoke_tp10_s$SEED
  EXTRA="--epochs 2 --virtual-epoch 3 --val-size 96 --workers 0"
  DEV=cpu
else
  TAG=tp10_tr_s$SEED
  EXTRA="--epochs 3272 --workers 2"
fi
echo "$(date +%F" "%H:%M) старт $TAG на $U ($DEV), режим $MODE, добавки [$EXTRA]"
CUDA_VISIBLE_DEVICES="$U" python3 train_dir_tp_k10.py --tag "$TAG" --outdir "$PWD" \
    --data-dir "$DATA" --device "$DEV" --grad-ckpt \
    --lr 1e-3 --lr-min 1e-5 --clip 1.0 --centered --norm-pen 0.1 \
    --filter fclast_L2_N3_v23_s1 --filter-thr 0.5 \
    --aux-hit 1.0 --sig-block --sig-w 1.0 --point-weight 1.0 \
    --init-dir "$INIT" $EXTRA --seed "$SEED" \
    < /dev/null > "out_${TAG}.txt" 2>&1
C=$?
# 16.11: в run_tp.sh здесь стояло (код $?) в одной строке с $(date …). Подстановка команды
# выполняется РАНЬШЕ раскрытия $? и обнуляет его, поэтому там всегда печаталось «код 0», даже
# когда python падал. Проверено: bash -c 'false; echo "$(:) $?"' даёт 0. Код снимается до echo.
echo "$(date +%F" "%H:%M) финиш $TAG (код $C)"
