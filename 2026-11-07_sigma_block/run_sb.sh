#!/usr/bin/env bash
# Повтор ступеней лестницы, которые шли с головой sigma, но с ВЕРНОЙ блокировкой её градиента.
# Рецепт списан с run_lad.sh (закрытый скрипт не правлен) — отличие ровно одно: вместо --nll стоит
# --sig-block. Источник переноса тот же чекпойнт лестницы; трейнер препарирует его сам
# (голова на 4 выхода делится на направление и отдельную голову sigma, веса один в один).
# Вызов: ./run_sb.sh <UUID карты> <ступень: sbfull|sbtr|sbtrb|sbtrc> <зерно> [PID, за которым ждать]
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DATA=/home/levos/experiments/data_direction_cutnet
SCRIPT=train_dir_sigblock.py
INIT=/home/levos/experiments/2026-10-24_direction_v23/checkpoints/best_dir_v23_s0.pt
U=$1; RUNG=$2; SEED=$3; WAIT=${4:-0}
case "$RUNG" in
  sbfull) TAG=sb_full_s$SEED; EP=818;  EXTRA="--aux-hit 1.0 --sig-block" ;;
  sbtr)   TAG=sb_tr_s$SEED;   EP=818;  EXTRA="--aux-hit 1.0 --sig-block --init-dir $INIT" ;;
  sbtrb)  TAG=sb_trb_s$SEED;  EP=1636; EXTRA="--aux-hit 1.0 --sig-block --init-dir $INIT" ;;
  sbtrc)  TAG=sb_trc_s$SEED;  EP=3272; EXTRA="--aux-hit 1.0 --sig-block --init-dir $INIT" ;;
  *)      echo "неизвестная ступень: $RUNG"; exit 2 ;;
esac
# Ожидание освобождения карты — только чтением /proc, никаких сигналов никому не посылается.
if [ "$WAIT" != "0" ]; then
  while [ -d "/proc/$WAIT" ]; do sleep 60; done
  sleep 60
fi
echo "$(date +%F" "%H:%M) старт $TAG на $U: ступень $RUNG, эпох $EP, данные $DATA, добавки [$EXTRA]"
CUDA_VISIBLE_DEVICES="$U" python3 "$SCRIPT" --tag "$TAG" --outdir "$PWD" \
    --data-dir "$DATA" --device cuda:0 --workers 2 --epochs "$EP" --grad-ckpt \
    --lr 1e-3 --lr-min 1e-5 --clip 1.0 --centered --norm-pen 0.1 \
    --filter fclast_L2_N3_v23_s1 --filter-thr 0.5 $EXTRA --seed "$SEED" \
    < /dev/null > "out_${TAG}.txt" 2>&1
echo "$(date +%F" "%H:%M) финиш $TAG (код $?)"
