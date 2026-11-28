#!/usr/bin/env bash
# Перенос с полного набора на шарды ката: тот же рецепт (aux + σ, фильтр 0.5), но старт не со случайных
# весов, а с сети направления, обученной на ВСЕХ 7 854 833 событиях (dir_combo_loop_s1, 2026-10-13).
# Повод: обучение ката видит 973 357 событий — 12.4 % набора, и ни одна закрытая ось (глубина петли,
# число слоёв, состав добавок) полку 1.6° не сдвинула. Ось «сколько событий видела сеть» не проверялась.
# Контроль — combo_s0..s2 (случайный старт, те же данные, 818 эпох): 1.62 / 1.65 / 1.65°.
# Критерий назван ДО прогона, см. NOTES.md.
# Вызов: ./run_transfer.sh <UUID карты> <зерно> [PID, за которым ждать]
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
INIT=/home/levos/experiments/2026-10-13_direction_k4/checkpoints/best_dir_combo_loop_s1.pt
U=$1; SEED=$2; WAIT=${3:-0}; TAG=transfer_s${SEED}
# Ожидание освобождения карты — только чтением /proc, никаких сигналов никому не посылается.
if [ "$WAIT" != "0" ]; then
  while [ -d "/proc/$WAIT" ]; do sleep 60; done
  sleep 60
fi
echo "$(date +%F" "%H:%M) старт $TAG на $U, веса $INIT"
CUDA_VISIBLE_DEVICES="$U" python3 train_dir_transfer.py --tag "$TAG" --outdir "$PWD" \
    --data-dir /home/levos/experiments/data_direction_cut --init-dir "$INIT" \
    --device cuda:0 --workers 2 --epochs 818 --grad-ckpt --lr 1e-3 --lr-min 1e-5 --clip 1.0 --centered \
    --norm-pen 0.1 --filter fclast_L2_N3 --filter-thr 0.5 --aux-hit 1.0 --nll --phys-edges --seed "$SEED" \
    < /dev/null > "out_${TAG}.txt" 2>&1
echo "$(date +%F" "%H:%M) финиш $TAG (код $?)"
