#!/usr/bin/env bash
# Прогон с плато-расписанием и двумя порогами. Рецепт ровно тот же, что у sb_tr_s0
# (перенос + вспомогательная потеря сигнал/шум + голова sigma с верной блокировкой);
# отличие одно — расписание темпа. Пороги 250/500 выведены в 2026-11-08_early_stop_criteria.
# Вызов: ./run_ps.sh <UUID карты> <зерно> [smoke]
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DATA=/home/levos/experiments/data_direction_cutnet
INIT=/home/levos/experiments/2026-10-24_direction_v23/checkpoints/best_dir_v23_s0.pt
U=$1; SEED=$2; MODE=${3:-full}
if [ "$MODE" = "smoke" ]; then
  TAG=smoke_ps_s$SEED
  EXTRA="--epochs 12 --virtual-epoch 20 --val-size 480 --pat-lr 2 --pat-stop 3 --min-epochs 0"
else
  TAG=ps_tr_s$SEED
  EXTRA="--epochs 6544 --pat-lr 250 --pat-stop 500 --min-epochs 3272"
fi
echo "$(date +%F" "%H:%M) старт $TAG на $U, режим $MODE, добавки [$EXTRA]"
CUDA_VISIBLE_DEVICES="$U" python3 train_dir_plateau.py --tag "$TAG" --outdir "$PWD" \
    --data-dir "$DATA" --device cuda:0 --workers 2 --grad-ckpt \
    --lr 1e-3 --lr-min 1e-5 --lr-factor 3 --smooth 25 --min-delta 0.002 \
    --clip 1.0 --centered --norm-pen 0.1 \
    --filter fclast_L2_N3_v23_s1 --filter-thr 0.5 \
    --aux-hit 1.0 --sig-block --init-dir "$INIT" $EXTRA --seed "$SEED" \
    < /dev/null > "out_${TAG}.txt" 2>&1
echo "$(date +%F" "%H:%M) финиш $TAG (код $?)"
