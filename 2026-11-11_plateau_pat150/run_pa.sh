#!/usr/bin/env bash
# Прогон 1 из двух, заказанных 11.11: то же плато-расписание, что у ps_tr_s0, но терпение
# 150 и 400 вместо 250 и 500. Код скрипта НЕ правлен — побитовая копия
# 2026-11-08_plateau_stop/train_dir_plateau.py (md5 4a1319f1b8b2ba6699cbb6d728729cac),
# все перемены переданы флагами.
#
# Потолка по эпохам НЕТ и запрета останавливаться раньше НЕТ (правило Льва 10.11: прогон с
# самоостановкой не ограничивать ничем, иначе ответ правила подменяется моим пределом).
# --epochs 10000000 стоит только потому, что скрипт требует этот аргумент для условия выхода;
# это не план и не потолок, а заведомо недосягаемое число.
# Вызов: ./run_pa.sh <UUID карты> <зерно> [smoke]
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DATA=/home/levos/experiments/data_direction_cutnet
INIT=/home/levos/experiments/2026-10-24_direction_v23/checkpoints/best_dir_v23_s0.pt
U=$1; SEED=$2; MODE=${3:-full}
DEV=cuda:0
if [ "$MODE" = "smoke" ]; then
  TAG=smoke_pa_s$SEED
  EXTRA="--epochs 12 --virtual-epoch 20 --val-size 480 --pat-lr 2 --pat-stop 3 --min-epochs 0"
elif [ "$MODE" = "cpusmoke" ]; then
  TAG=cpusmoke_pa_s$SEED
  EXTRA="--epochs 6 --virtual-epoch 3 --val-size 96 --workers 0 --pat-lr 2 --pat-stop 3 --min-epochs 0"
  DEV=cpu
else
  TAG=pa_tr_s$SEED
  EXTRA="--epochs 10000000 --pat-lr 150 --pat-stop 400 --min-epochs 0"
fi
echo "$(date +%F" "%H:%M) старт $TAG на $U, режим $MODE, добавки [$EXTRA]"
CUDA_VISIBLE_DEVICES="$U" python3 train_dir_plateau.py --tag "$TAG" --outdir "$PWD" \
    --data-dir "$DATA" --device "$DEV" --grad-ckpt \
    --lr 1e-3 --lr-min 1e-5 --lr-factor 3 --smooth 25 --min-delta 0.002 \
    --clip 1.0 --centered --norm-pen 0.1 \
    --filter fclast_L2_N3_v23_s1 --filter-thr 0.5 \
    --aux-hit 1.0 --sig-block --init-dir "$INIT" $EXTRA --seed "$SEED" \
    < /dev/null > "out_${TAG}.txt" 2>&1
echo "$(date +%F" "%H:%M) финиш $TAG (код $?)"
