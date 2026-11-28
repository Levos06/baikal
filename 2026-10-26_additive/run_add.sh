#!/usr/bin/env bash
# Добавления к новой базе (честный кат, 2.5° в кате): по одной примочке за прогон.
# База целиком: с нуля, жёсткий фильтр 0.5, затухание шага, обрезка, центрированные признаки, физ. рёбра.
# Вызов: ./run_add.sh <UUID карты> <PID, за которым встать; 0 — сразу> <что> [что ...]
#   что: base | aux | sigma | softfilter | init
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DATA=/home/levos/experiments/data_direction_cut
U=$1; WAIT=$2; shift 2
if [ "$WAIT" != "0" ]; then
  while kill -0 "$WAIT" 2>/dev/null; do sleep 60; done
  sleep 60
fi
for WHAT in "$@"; do
  TAG=add_${WHAT}_s0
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
      --norm-pen 0.1 --filter fclast_L2_N3 --filter-thr "$THR" $AUX $NLL $INIT --phys-edges --seed 0 \
      < /dev/null > "out_${TAG}.txt" 2>&1
  echo "$(date +%F" "%H:%M) финиш $TAG (код $?)"
done
