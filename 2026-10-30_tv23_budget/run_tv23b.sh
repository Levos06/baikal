#!/usr/bin/env bash
# Перенос И двойной бюджет на зафиксированном наборе v2.3: рецепт tv23_s0 с 1636 эпохами вместо 818.
# Повод: на v1 эти две оси складываются (1.545 → 1.328 по одному зерну), на v2.3 измерен только перенос
# (1.436°). Критерий назван ДО прогона, см. NOTES.md. Трейнер — побитовая копия train_dir_tv23.py.
# Вызов: ./run_tv23b.sh <UUID карты> <зерно> [PID, за которым ждать]
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
INIT=/home/levos/experiments/2026-10-24_direction_v23/checkpoints/best_dir_v23_s0.pt
U=$1; SEED=$2; WAIT=${3:-0}; TAG=tv23b_x2_s${SEED}
# Ожидание освобождения карты — только чтением /proc, никаких сигналов никому не посылается.
if [ "$WAIT" != "0" ]; then
  while [ -d "/proc/$WAIT" ]; do sleep 60; done
  sleep 60
fi
echo "$(date +%F" "%H:%M) старт $TAG на $U, веса $INIT, эпох 1636"
CUDA_VISIBLE_DEVICES="$U" python3 train_dir_tv23.py --tag "$TAG" --outdir "$PWD" \
    --data-dir /home/levos/experiments/data_direction_cut --init-dir "$INIT" \
    --epochs 1636 --grad-ckpt --lr 1e-3 --lr-min 1e-5 --clip 1.0 --centered --norm-pen 0.1 \
    --filter fclast_L2_N3_v23_s1 --filter-thr 0.5 --aux-hit 1.0 --nll --seed "$SEED" \
    < /dev/null > "out_${TAG}.txt" 2>&1
echo "$(date +%F" "%H:%M) финиш $TAG (код $?)"
