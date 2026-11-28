#!/usr/bin/env bash
# Перегон главы направления на зафиксированный набор признаков v2.3 (решение Льва 28.10).
# Своя папка и свой скрипт: 2026-10-28_input_v23 закрыт вердиктом, его код не правится.
# train_dir_v23mig.py — побитовая копия train_dir_v23cut.py оттуда.
# Вызов: ./run_v23mig.sh <UUID карты> <зерно> <combo|base> [PID, за которым ждать]
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
U=$1; SEED=$2; WHAT=$3; WAIT=${4:-0}
# Ожидание освобождения карты — только чтением /proc, никаких сигналов никому не посылается.
if [ "$WAIT" != "0" ]; then
  while [ -d "/proc/$WAIT" ]; do sleep 60; done
  sleep 60
fi
case "$WHAT" in
  combo) ADD="--aux-hit 1.0 --nll" ;;          # рецепт полки: вспомогательная потеря + голова σ
  base)  ADD="" ;;                              # база ката для таблицы абляции
  *) echo "неизвестно что: $WHAT"; exit 1 ;;
esac
TAG=v23mig_${WHAT}_s${SEED}
echo "$(date +%F" "%H:%M) старт $TAG на $U"
# shellcheck disable=SC2086
CUDA_VISIBLE_DEVICES="$U" python3 train_dir_v23mig.py --tag "$TAG" \
    --outdir "$PWD" --data-dir /home/levos/experiments/data_direction_cut \
    --epochs 818 --grad-ckpt --lr 1e-3 --lr-min 1e-5 --clip 1.0 --centered --norm-pen 0.1 \
    --filter fclast_L2_N3_v23_s1 --filter-thr 0.5 $ADD --seed "$SEED" \
    < /dev/null > "out_${TAG}.txt" 2>&1
echo "$(date +%F" "%H:%M) финиш $TAG (код $?)"
