#!/usr/bin/env bash
# Заказ Льва 14.11.2026: предложение Ивана Вячеславовича — набор точек на настоящем треке,
# расстояния от них до предсказанной прямой, усреднённые. Формализация согласована в чате 14.11.
#
# Побитовая копия пускателя run_pl.sh от 11.11, в которой изменены ровно три вещи: имя скрипта,
# тег прогона и этот заголовок. Все ключи — те же: четверной бюджет (3272 эпохи), косинус,
# признаки v2.3, голова σ с блокированным градиентом, вес точки 1, тот же фильтр, тот же перенос,
# то же зерно. Отличие от 11.11 живёт ВНУТРИ скрипта и состоит в одной строке потери.
# Вызов: ./run_tp.sh <UUID карты|cpu> <зерно> [smoke|cpusmoke]
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DATA=/home/levos/experiments/data_direction_cutnet
INIT=/home/levos/experiments/2026-10-24_direction_v23/checkpoints/best_dir_v23_s0.pt
U=$1; SEED=$2; MODE=${3:-full}
DEV=cuda:0
if [ "$MODE" = "smoke" ]; then
  TAG=smoke_tp_s$SEED
  EXTRA="--epochs 3 --virtual-epoch 6 --val-size 192 --workers 0"
elif [ "$MODE" = "cpusmoke" ]; then
  TAG=cpusmoke_tp_s$SEED
  EXTRA="--epochs 2 --virtual-epoch 3 --val-size 96 --workers 0"
  DEV=cpu
else
  TAG=tp_tr_s$SEED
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
echo "$(date +%F" "%H:%M) финиш $TAG (код $?)"
