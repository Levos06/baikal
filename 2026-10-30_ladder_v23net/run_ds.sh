#!/usr/bin/env bash
# Ступень 9 лестницы: полный рецепт (aux + NLL) с БЛОКИРОВКОЙ градиента головы sigma на кодировщик.
# Отдельный пускатель, а не ветка в run_lad.sh: в живом run_lad.sh сидят ожидающие карты, bash читает
# скрипт по ходу исполнения, и правка на лету ломает очередь. Тренер train_dir_lad_ds.py — копия
# train_dir_lad.py с единственной добавкой --detach-sigma (md5 и диф в NOTES.md).
# Вызов: ./run_ds.sh <UUID карты> <зерно> [PID, за которым ждать]
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DATA=/home/levos/experiments/data_direction_cutnet
U=$1; SEED=$2; WAIT=${3:-0}; TAG=lad_ds_s${SEED}
if [ "$WAIT" != "0" ]; then
  while [ -d "/proc/$WAIT" ]; do sleep 60; done
  sleep 60
fi
echo "$(date +%F" "%H:%M) старт $TAG на $U: ступень 3 + блокировка градиента sigma, 818 эпох"
CUDA_VISIBLE_DEVICES="$U" python3 train_dir_lad_ds.py --tag "$TAG" --outdir "$PWD" \
    --data-dir "$DATA" --device cuda:0 --workers 2 --epochs 818 --grad-ckpt \
    --lr 1e-3 --lr-min 1e-5 --clip 1.0 --centered --norm-pen 0.1 \
    --filter fclast_L2_N3_v23_s1 --filter-thr 0.5 --aux-hit 1.0 --nll --detach-sigma \
    --seed "$SEED" < /dev/null > "out_${TAG}.txt" 2>&1
echo "$(date +%F" "%H:%M) финиш $TAG (код $?)"
