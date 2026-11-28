#!/usr/bin/env bash
# То же, что run_budget.sh, но с выбором зерна и карты на 64. Отдельный файл, потому что run_budget.sh
# прямо сейчас исполняется на 62 — править исполняющийся скрипт нельзя.
# Вызов: ./run_budget_seed.sh <UUID карты> <зерно> [PID, за которым ждать]
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
U=$1; SEED=$2; WAIT=${3:-0}; TAG=budget_x2_s${SEED}
# Ожидание освобождения карты — только чтением /proc, никаких сигналов никому не посылается.
if [ "$WAIT" != "0" ]; then
  while [ -d "/proc/$WAIT" ]; do sleep 60; done
  sleep 60
fi
echo "$(date +%F" "%H:%M) старт $TAG на $U"
CUDA_VISIBLE_DEVICES="$U" python3 train_dir_budget.py --tag "$TAG" --outdir "$PWD" \
    --data-dir /home/levos/experiments/data_direction_cut \
    --device cuda:0 --workers 2 --epochs 1636 --grad-ckpt --lr 1e-3 --lr-min 1e-5 --clip 1.0 --centered \
    --norm-pen 0.1 --filter fclast_L2_N3 --filter-thr 0.5 --aux-hit 1.0 --nll --phys-edges --seed "$SEED" \
    < /dev/null > "out_${TAG}.txt" 2>&1
echo "$(date +%F" "%H:%M) финиш $TAG (код $?)"
