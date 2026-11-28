#!/usr/bin/env bash
# Ступень 11: рецепт ступени 5 (trb) на ЧЕТВЕРНОМ бюджете — 3272 эпохи вместо 1636.
# Отдельный файл, а не новый случай в run_lad.sh: run_lad.sh — код закрытых ступеней, править его нельзя.
# Вопрос ступени: исчерпан ли бюджет на 1636 эпохах. Критерий назван в NOTES.md ДО запуска.
# Всё, кроме числа эпох, побитово совпадает с ветвью trb (перенос + aux-hit + nll).
# Вызов: ./run_trc.sh <UUID карты> <зерно> [PID, за которым ждать]
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DATA=/home/levos/experiments/data_direction_cutnet
SCRIPT=train_dir_lad.py
INIT=/home/levos/experiments/2026-10-24_direction_v23/checkpoints/best_dir_v23_s0.pt
U=$1; SEED=$2; WAIT=${3:-0}
TAG=lad_trc_s$SEED; EP=3272; EXTRA="--aux-hit 1.0 --nll --init-dir $INIT"
# Ожидание освобождения карты — только чтением /proc, никаких сигналов никому не посылается.
if [ "$WAIT" != "0" ]; then
  while [ -d "/proc/$WAIT" ]; do sleep 60; done
  sleep 60
fi
echo "$(date +%F" "%H:%M) старт $TAG на $U: ступень 11 (trc), эпох $EP, данные $DATA, добавки [$EXTRA]"
CUDA_VISIBLE_DEVICES="$U" python3 "$SCRIPT" --tag "$TAG" --outdir "$PWD" \
    --data-dir "$DATA" --device cuda:0 --workers 2 --epochs "$EP" --grad-ckpt \
    --lr 1e-3 --lr-min 1e-5 --clip 1.0 --centered --norm-pen 0.1 \
    --filter fclast_L2_N3_v23_s1 --filter-thr 0.5 $EXTRA --seed "$SEED" \
    < /dev/null > "out_${TAG}.txt" 2>&1
echo "$(date +%F" "%H:%M) финиш $TAG (код $?)"
