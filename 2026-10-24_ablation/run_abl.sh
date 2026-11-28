#!/usr/bin/env bash
# Абляция базового рецепта: по одной снятой части за прогон (поручение Ивана Вячеславовича 23.10, п. 6).
# База — dir_softfilter_s0, 2.5° в кате. Все флаги ниже повторяют её дословно, кроме снятой части.
# Вызов: ./run_abl.sh <UUID карты> <PID прогона, за которым встать в очередь; 0 — сразу> <часть> [часть ...]
#   части: no_aux | no_sigma | no_decay | no_filter
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
U=$1; WAIT=$2; shift 2
if [ "$WAIT" != "0" ]; then
  while kill -0 "$WAIT" 2>/dev/null; do sleep 60; done
  sleep 60
fi
for PART in "$@"; do
  TAG=abl_${PART}_s0
  # база целиком; снятая часть подменяет свой кусок
  AUX="--aux-hit 1.0"; NLL="--nll"; LRMIN="--lr-min 1e-5"; FILT="--filter fclast_L2_N3 --filter-thr 0.01"
  case "$PART" in
    no_aux)    AUX="--aux-hit 0.0" ;;
    no_sigma)  NLL="" ;;
    no_decay)  LRMIN="--lr-min 1e-3" ;;   # равен --lr: затухания нет
    no_filter) FILT="" ;;
    *) echo "неизвестная часть: $PART"; exit 1 ;;
  esac
  echo "$(date +%F" "%H:%M) старт $TAG на $U"
  # shellcheck disable=SC2086
  CUDA_VISIBLE_DEVICES="$U" python3 train_dir_abl.py --tag "$TAG" \
      --outdir /home/levos/experiments/2026-10-24_ablation \
      --device cuda:0 --workers 2 --epochs 818 --grad-ckpt --lr 1e-3 $LRMIN --clip 1.0 --centered \
      --norm-pen 0.1 $FILT --init-from fclast_L2_N3 $AUX --phys-edges $NLL --seed 0 \
      < /dev/null > "out_${TAG}.txt" 2>&1
  echo "$(date +%F" "%H:%M) финиш $TAG (код $?)"
done
