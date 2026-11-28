#!/usr/bin/env bash
# Подбор веса вспомогательной потери по хитам (поручение Ивана Вячеславовича 23.10, п. 5:
# «градиенты двух потерь несопоставимы по масштабу»). База — рецепт мягкого фильтра, вес 1.0 = 2.5° в кате.
# Вызов: ./run_aux.sh <UUID карты> <PID прогона, за которым встать; 0 — сразу> <вес> [вес ...]
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
U=$1; WAIT=$2; shift 2
if [ "$WAIT" != "0" ]; then
  while kill -0 "$WAIT" 2>/dev/null; do sleep 60; done
  sleep 60
fi
for W in "$@"; do
  TAG=aux_w${W}_s0
  echo "$(date +%F" "%H:%M) старт $TAG на $U"
  CUDA_VISIBLE_DEVICES="$U" python3 train_dir_aux.py --tag "$TAG" \
      --outdir /home/levos/experiments/2026-10-25_aux_weight \
      --device cuda:0 --workers 2 --epochs 818 --grad-ckpt --lr 1e-3 --lr-min 1e-5 --clip 1.0 --centered \
      --norm-pen 0.1 --filter fclast_L2_N3 --filter-thr 0.01 --init-from fclast_L2_N3 \
      --aux-hit "$W" --phys-edges --nll --seed 0 < /dev/null > "out_${TAG}.txt" 2>&1
  echo "$(date +%F" "%H:%M) финиш $TAG (код $?)"
done
