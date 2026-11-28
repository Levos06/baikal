#!/usr/bin/env bash
# Плотная подсказка по хитам: геометрия хита относительно истинного трека — продольная координата s
# (центрированная по событию, так уходит неизвестное t₀) и расстояние до трека ρ, в единицах 30 м.
# Это то, что осталось от идеи Ивана Вячеславовича про «время активации хита» после контроля
# 2026-10-29_hit_time: само время читается из входа на 98.7 %, а геометрия относительно трека — нет.
# Рецепт в остальном — ровно контрольный combo (aux + σ, phys_edges, фильтр 0.5, 818 эпох, случайный старт).
# Критерий назван ДО прогона, см. NOTES.md.
# Вызов: ./run_hitgeom.sh <UUID карты> <зерно> <вес подсказки> [PID, за которым ждать]
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
U=$1; SEED=$2; W=$3; WAIT=${4:-0}; TAG=hitgeom_w${W}_s${SEED}
# Ожидание освобождения карты — только чтением /proc, никаких сигналов никому не посылается.
if [ "$WAIT" != "0" ]; then
  while [ -d "/proc/$WAIT" ]; do sleep 60; done
  sleep 60
fi
echo "$(date +%F" "%H:%M) старт $TAG на $U, вес подсказки $W"
CUDA_VISIBLE_DEVICES="$U" python3 train_dir_hitgeom.py --tag "$TAG" --outdir "$PWD" \
    --device cuda:0 --workers 2 --epochs 818 --grad-ckpt --lr 1e-3 --lr-min 1e-5 --clip 1.0 --centered \
    --norm-pen 0.1 --filter fclast_L2_N3 --filter-thr 0.5 --aux-hit 1.0 --nll --phys-edges \
    --hit-geom "$W" --seed "$SEED" < /dev/null > "out_${TAG}.txt" 2>&1
echo "$(date +%F" "%H:%M) финиш $TAG (код $?)"
