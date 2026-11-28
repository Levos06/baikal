#!/usr/bin/env bash
# Упирается ли полка 1.6° в бюджет обучения: тот же рецепт (aux + σ), но 1636 эпох вместо 818.
# Расписание шага привязано к --epochs, так что это честное удвоение бюджета: шаг спадает от 1e-3 до
# 1e-5 вдвое медленнее, а не «те же 818 эпох плюс добавка».
# Контроль — combo_s0..s2 (818 эпох): 1.62 / 1.65 / 1.65°, разброс 0.03°.
# Критерий назван ДО прогона (см. NOTES.md): <=1.50 бюджет важен; 1.55-1.70 полка не в бюджете;
# >=1.75 длинное расписание вредит.
# train_dir_budget.py — побитовая копия train_dir_add.py (закрытый код не правится).
# Вызов: ./run_budget.sh <UUID карты> [PID, за которым ждать]
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
U=$1; WAIT=${2:-0}; TAG=budget_x2_s0
# Ожидание освобождения карты — только чтением /proc, никаких сигналов никому не посылается.
if [ "$WAIT" != "0" ]; then
  while [ -d "/proc/$WAIT" ]; do sleep 60; done
  sleep 60
fi
echo "$(date +%F" "%H:%M) старт $TAG на $U"
CUDA_VISIBLE_DEVICES="$U" python3 train_dir_budget.py --tag "$TAG" --outdir "$PWD" \
    --data-dir /home/levos/experiments/data_direction_cut \
    --device cuda:0 --workers 2 --epochs 1636 --grad-ckpt --lr 1e-3 --lr-min 1e-5 --clip 1.0 --centered \
    --norm-pen 0.1 --filter fclast_L2_N3 --filter-thr 0.5 --aux-hit 1.0 --nll --phys-edges --seed 0 \
    < /dev/null > "out_${TAG}.txt" 2>&1
echo "$(date +%F" "%H:%M) финиш $TAG (код $?)"
