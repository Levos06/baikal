#!/usr/bin/env bash
# Насколько устойчиво 1.6° — число, которое мы называем везде.
# Повод: 27.10 выяснилось, что база по трём зёрнам даёт 2.5 / 2.7 / 3.3, то есть разброс 0.8°.
# Лучший рецепт (вспомогательная потеря + голова σ) посчитан пока на ОДНОМ зерне, и 1.6° у него
# против 1.7° у одиночных добавок — разница меньше разброса базы. Прежде чем показывать 1.6°
# Ивану Вячеславовичу в пятницу, надо знать разброс самого этого рецепта.
# Своя папка и свой скрипт, потому что в run_add_seed.sh серии нет случая «две добавки сразу»,
# а дописывать в закрытый эксперимент нельзя. train_dir_combo.py — побитовая копия train_dir_add.py.
# Критерий назван ДО прогона: если зёрна лягут в пределах 0.1° друг от друга, 1.6° называем как есть;
# если разброс будет как у базы (сотни тысячных и больше), в пятницу называем диапазон, а не точку.
# Вызов: ./run_combo_seed.sh <UUID карты> <зерно> [PID, за которым ждать]
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
U=$1; SEED=$2; WAIT=${3:-0}; TAG=combo_s${SEED}
# Ожидание освобождения карты — только чтением /proc, никаких сигналов никому не посылается.
if [ "$WAIT" != "0" ]; then
  while [ -d "/proc/$WAIT" ]; do sleep 60; done
  sleep 60
fi
echo "$(date +%F" "%H:%M) старт $TAG на $U"
CUDA_VISIBLE_DEVICES="$U" python3 train_dir_combo.py --tag "$TAG" --outdir "$PWD" \
    --data-dir /home/levos/experiments/data_direction_cut \
    --device cuda:0 --workers 2 --epochs 818 --grad-ckpt --lr 1e-3 --lr-min 1e-5 --clip 1.0 --centered \
    --norm-pen 0.1 --filter fclast_L2_N3 --filter-thr 0.5 --aux-hit 1.0 --nll --phys-edges --seed "$SEED" \
    < /dev/null > "out_${TAG}.txt" 2>&1
echo "$(date +%F" "%H:%M) финиш $TAG (код $?)"
