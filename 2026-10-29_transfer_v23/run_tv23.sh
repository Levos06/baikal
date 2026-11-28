#!/usr/bin/env bash
# Перенос с полного набора на кат — тот же приём, что дал 1.545/1.544° на v1, но на зафиксированном
# наборе признаков v2.3. Старт с весов dir_v23_s0 (2026-10-24_direction_v23, обучена на всём
# data_direction_nu), рецепт и фильтр — ровно как у контроля v23cut/v23mig. Критерий — в NOTES.md.
# Вызов: ./run_tv23.sh <UUID карты> <зерно> [PID, за которым ждать]
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
INIT=/home/levos/experiments/2026-10-24_direction_v23/checkpoints/best_dir_v23_s0.pt
U=$1; SEED=$2; WAIT=${3:-0}; TAG=tv23_s${SEED}
# Ожидание освобождения карты — только чтением /proc, никаких сигналов никому не посылается.
if [ "$WAIT" != "0" ]; then
  while [ -d "/proc/$WAIT" ]; do sleep 60; done
  sleep 60
fi
echo "$(date +%F" "%H:%M) старт $TAG на $U, веса $INIT"
CUDA_VISIBLE_DEVICES="$U" python3 train_dir_tv23.py --tag "$TAG" --outdir "$PWD" \
    --data-dir /home/levos/experiments/data_direction_cut --init-dir "$INIT" \
    --device cuda:0 --workers 2 --epochs 818 --grad-ckpt --lr 1e-3 --lr-min 1e-5 --clip 1.0 --centered \
    --norm-pen 0.1 --filter fclast_L2_N3_v23_s1 --filter-thr 0.5 --aux-hit 1.0 --nll --seed "$SEED" \
    < /dev/null > "out_${TAG}.txt" 2>&1
echo "$(date +%F" "%H:%M) финиш $TAG (код $?)"
