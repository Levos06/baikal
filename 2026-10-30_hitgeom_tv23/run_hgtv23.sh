#!/usr/bin/env bash
# Плотная подсказка на геометрию хита (s̃ и ρ) в режиме переноса на зафиксированном наборе v2.3.
# Рецепт — побитово tv23 (перенос с полного набора, 1.436°), добавлен один флаг --hit-geom 1.0.
# Зачем именно так: на v1 подсказка дала 1.509° против контроля 1.62–1.65, но на чистом наборе
# разброс со случайного старта 0.52°, и ось там не читается (2026-10-28_v23_migration, 30.10 06:20);
# в режиме переноса разброс мал, поэтому мерить подсказку надо здесь. Критерий — в NOTES.md.
# Вызов: ./run_hgtv23.sh <UUID карты> <зерно> <вес подсказки> [PID, за которым ждать]
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
INIT=/home/levos/experiments/2026-10-24_direction_v23/checkpoints/best_dir_v23_s0.pt
U=$1; SEED=$2; W=$3; WAIT=${4:-0}; TAG=hgtv23_w${W}_s${SEED}
# Ожидание освобождения карты — только чтением /proc, никаких сигналов никому не посылается.
if [ "$WAIT" != "0" ]; then
  while [ -d "/proc/$WAIT" ]; do sleep 60; done
  sleep 60
fi
echo "$(date +%F" "%H:%M) старт $TAG на $U, веса $INIT, вес подсказки $W"
CUDA_VISIBLE_DEVICES="$U" python3 train_dir_hgtv23.py --tag "$TAG" --outdir "$PWD" \
    --data-dir /home/levos/experiments/data_direction_cut --init-dir "$INIT" \
    --device cuda:0 --workers 2 --epochs 818 --grad-ckpt --lr 1e-3 --lr-min 1e-5 --clip 1.0 --centered \
    --norm-pen 0.1 --filter fclast_L2_N3_v23_s1 --filter-thr 0.5 --aux-hit 1.0 --nll \
    --hit-geom "$W" --seed "$SEED" < /dev/null > "out_${TAG}.txt" 2>&1
echo "$(date +%F" "%H:%M) финиш $TAG (код $?)"
