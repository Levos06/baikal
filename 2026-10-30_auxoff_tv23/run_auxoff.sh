#!/usr/bin/env bash
# Подсказка на уровне хита, выключенная В РЕЖИМЕ ПЕРЕНОСА на v2.3. Всё как у контроля tv23_s0 (1.436°),
# включая стартовые веса и зерно, кроме одного: вес вспомогательной потери сигнал/шум по хитам 0 вместо 1.
# Голова при этом остаётся в архитектуре (--keep-aux-head 1), поэтому параметров те же 2 127 110 и веса
# переноса кладутся строго — разница с контролем ровно одна и она в весе потери. Критерий — в NOTES.md.
# Вызов: ./run_auxoff.sh <UUID карты> <зерно> [PID, за которым ждать]
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
INIT=/home/levos/experiments/2026-10-24_direction_v23/checkpoints/best_dir_v23_s0.pt
U=$1; SEED=$2; WAIT=${3:-0}; TAG=auxoff_s${SEED}
# Ожидание освобождения карты — только чтением /proc, никаких сигналов никому не посылается.
if [ "$WAIT" != "0" ]; then
  while [ -d "/proc/$WAIT" ]; do sleep 60; done
  sleep 60
fi
echo "$(date +%F" "%H:%M) старт $TAG на $U, веса $INIT, подсказка на уровне хита выключена"
CUDA_VISIBLE_DEVICES="$U" python3 train_dir_auxoff.py --tag "$TAG" --outdir "$PWD" \
    --data-dir /home/levos/experiments/data_direction_cut --init-dir "$INIT" \
    --device cuda:0 --workers 2 --epochs 818 --grad-ckpt --lr 1e-3 --lr-min 1e-5 --clip 1.0 --centered \
    --norm-pen 0.1 --filter fclast_L2_N3_v23_s1 --filter-thr 0.5 --aux-hit 0.0 --keep-aux-head 1 --nll \
    --seed "$SEED" < /dev/null > "out_${TAG}.txt" 2>&1
echo "$(date +%F" "%H:%M) финиш $TAG (код $?)"
