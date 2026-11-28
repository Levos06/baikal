#!/usr/bin/env bash
# Перенос И двойной бюджет вместе: старт с весов полного набора (как 2026-10-28_transfer_full) и
# 1636 эпох вместо 818 (как 2026-10-28_budget). Повод: обе оси по одиночке сдвинули полку 1.6° —
# перенос дал 1.545/1.544°, двойной бюджет 1.509°, — и неизвестно, складываются они или это одно и то же
# (дополнительная оптимизация). Критерий назван ДО прогона, см. NOTES.md.
# Трейнер — побитовая копия train_dir_transfer.py из 2026-10-28_transfer_full (md5 в NOTES.md).
# Вызов: ./run_tb.sh <UUID карты> <зерно> [PID, за которым ждать]
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
INIT=/home/levos/experiments/2026-10-13_direction_k4/checkpoints/best_dir_combo_loop_s1.pt
U=$1; SEED=$2; WAIT=${3:-0}; TAG=tb_x2_s${SEED}
# Ожидание освобождения карты — только чтением /proc, никаких сигналов никому не посылается.
if [ "$WAIT" != "0" ]; then
  while [ -d "/proc/$WAIT" ]; do sleep 60; done
  sleep 60
fi
echo "$(date +%F" "%H:%M) старт $TAG на $U, веса $INIT, эпох 1636"
CUDA_VISIBLE_DEVICES="$U" python3 train_dir_transfer.py --tag "$TAG" --outdir "$PWD" \
    --data-dir /home/levos/experiments/data_direction_cut --init-dir "$INIT" \
    --device cuda:0 --workers 2 --epochs 1636 --grad-ckpt --lr 1e-3 --lr-min 1e-5 --clip 1.0 --centered \
    --norm-pen 0.1 --filter fclast_L2_N3 --filter-thr 0.5 --aux-hit 1.0 --nll --phys-edges --seed "$SEED" \
    < /dev/null > "out_${TAG}.txt" 2>&1
echo "$(date +%F" "%H:%M) финиш $TAG (код $?)"
