#!/usr/bin/env bash
# Полка 1.6° оказалась про ПОИСК, а не про информацию (2026-10-28_angle_limit). Бюджет проверяется длиной
# расписания (2026-10-28_budget), здесь проверяется шаг: батч 96 вместо 48 и скорость 2e-3 вместо 1e-3
# (линейное правило), при РАВНОМ числе просмотренных событий и равном времени — для этого виртуальная
# эпоха вдвое короче (100 батчей вместо 200). Меняются ровно две связанные величины, остальное как у
# контроля combo_s0..s2 (1.62 / 1.65 / 1.65°).
# train_dir_batchlr.py — побитовая копия train_dir_add.py (закрытый код не правится).
# Вызов: ./run_batch_lr.sh <UUID карты> <зерно> [PID, за которым ждать]
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
U=$1; SEED=$2; WAIT=${3:-0}; TAG=batchlr_s${SEED}
# Ожидание освобождения карты — только чтением /proc, никаких сигналов никому не посылается.
if [ "$WAIT" != "0" ]; then
  while [ -d "/proc/$WAIT" ]; do sleep 60; done
  sleep 60
fi
echo "$(date +%F" "%H:%M) старт $TAG на $U"
CUDA_VISIBLE_DEVICES="$U" python3 train_dir_batchlr.py --tag "$TAG" --outdir "$PWD" \
    --data-dir /home/levos/experiments/data_direction_cut \
    --device cuda:0 --workers 2 --epochs 818 --virtual-epoch 100 --batch 96 --grad-ckpt \
    --lr 2e-3 --lr-min 2e-5 --clip 1.0 --centered \
    --norm-pen 0.1 --filter fclast_L2_N3 --filter-thr 0.5 --aux-hit 1.0 --nll --phys-edges --seed "$SEED" \
    < /dev/null > "out_${TAG}.txt" 2>&1
echo "$(date +%F" "%H:%M) финиш $TAG (код $?)"
