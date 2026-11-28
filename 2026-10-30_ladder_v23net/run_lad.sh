#!/usr/bin/env bash
# Лестница добавлений для рассказа Ивану Вячеславовичу 06.11: признаки v2.3, кат 8:2 ПО ПРЕДСКАЗАНИЮ СЕТИ
# (шарды data_direction_cutnet, нарезаны 2026-10-30_cutnet_shards). Каждая ступень = предыдущая плюс одна
# перемена; флаги ступеней видны ниже в одном месте, и они же пишутся в шапку лога прогона.
# Трейнер train_dir_lad.py — побитовая копия закрытого train_dir_tv23.py (md5 в NOTES.md), код не правлен:
# все ручки этих пяти ступеней в нём уже есть.
# Вызов: ./run_lad.sh <UUID карты> <ступень: nocut|base|aux|full|tr|trb> <зерно> [PID, за которым ждать]
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CUTNET=/home/levos/experiments/data_direction_cutnet
FULL=/home/levos/experiments/data_direction_nu
DATA=$CUTNET            # ступени 1..5 учатся на вырезке по сети
SCRIPT=train_dir_lad.py
INIT=/home/levos/experiments/2026-10-24_direction_v23/checkpoints/best_dir_v23_s0.pt
U=$1; RUNG=$2; SEED=$3; WAIT=${4:-0}
case "$RUNG" in
  # Ступень 0: единственное отличие от base — обучение идёт по ВСЕМ событиям, а проверка остаётся на той
  # же вырезке по сети. Отдельный трейнер нужен только ради ключа --val-dir (см. make_nocut.py).
  nocut) TAG=lad_nocut_s$SEED; EP=818; EXTRA="--aux-hit 0.0 --val-dir $CUTNET"; DATA=$FULL; SCRIPT=train_dir_lad_nocut.py ;;
  base) TAG=lad_base_s$SEED; EP=818;  EXTRA="--aux-hit 0.0" ;;
  aux)  TAG=lad_aux_s$SEED;  EP=818;  EXTRA="--aux-hit 1.0" ;;
  full) TAG=lad_full_s$SEED; EP=818;  EXTRA="--aux-hit 1.0 --nll" ;;
  tr)   TAG=lad_tr_s$SEED;   EP=818;  EXTRA="--aux-hit 1.0 --nll --init-dir $INIT" ;;
  trb)  TAG=lad_trb_s$SEED;  EP=1636; EXTRA="--aux-hit 1.0 --nll --init-dir $INIT" ;;
  *)    echo "неизвестная ступень: $RUNG"; exit 2 ;;
esac
# Ожидание освобождения карты — только чтением /proc, никаких сигналов никому не посылается.
if [ "$WAIT" != "0" ]; then
  while [ -d "/proc/$WAIT" ]; do sleep 60; done
  sleep 60
fi
echo "$(date +%F" "%H:%M) старт $TAG на $U: ступень $RUNG, эпох $EP, данные $DATA, добавки [$EXTRA]"
CUDA_VISIBLE_DEVICES="$U" python3 "$SCRIPT" --tag "$TAG" --outdir "$PWD" \
    --data-dir "$DATA" --device cuda:0 --workers 2 --epochs "$EP" --grad-ckpt \
    --lr 1e-3 --lr-min 1e-5 --clip 1.0 --centered --norm-pen 0.1 \
    --filter fclast_L2_N3_v23_s1 --filter-thr 0.5 $EXTRA --seed "$SEED" \
    < /dev/null > "out_${TAG}.txt" 2>&1
echo "$(date +%F" "%H:%M) финиш $TAG (код $?)"
