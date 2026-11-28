#!/usr/bin/env bash
# То же, что run_add.sh, но с выбором зерна: нужен, чтобы померить разброс базы между прогонами.
# Отдельный файл, потому что run_add.sh сейчас исполняется — править его на ходу нельзя.
# Вызов: ./run_add_seed.sh <UUID карты> <PID, за которым встать; 0 — сразу> <зерно> <что>
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DATA=/home/levos/experiments/data_direction_cut
U=$1; WAIT=$2; SEED=$3; WHAT=$4
if [ "$WAIT" != "0" ]; then
  while kill -0 "$WAIT" 2>/dev/null; do sleep 60; done
  sleep 60
fi
TAG=add_${WHAT}_s${SEED}
AUX=""; NLL=""; THR="0.5"; INIT=""
case "$WHAT" in
  base)       ;;
  aux)        AUX="--aux-hit 1.0" ;;
  sigma)      NLL="--nll" ;;
  softfilter) THR="0.01" ;;
  init)       INIT="--init-from fclast_L2_N3" ;;
  *) echo "неизвестное добавление: $WHAT"; exit 1 ;;
esac
echo "$(date +%F" "%H:%M) старт $TAG на $U"
# shellcheck disable=SC2086
CUDA_VISIBLE_DEVICES="$U" python3 train_dir_add.py --tag "$TAG" --outdir "$PWD" --data-dir "$DATA" \
    --device cuda:0 --workers 2 --epochs 818 --grad-ckpt --lr 1e-3 --lr-min 1e-5 --clip 1.0 --centered \
    --norm-pen 0.1 --filter fclast_L2_N3 --filter-thr "$THR" $AUX $NLL $INIT --phys-edges --seed "$SEED" \
    < /dev/null > "out_${TAG}.txt" 2>&1
echo "$(date +%F" "%H:%M) финиш $TAG (код $?)"
