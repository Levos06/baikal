#!/usr/bin/env bash
# Ступени точки трека для рассказа 06.11: 7 (якорь + поперечный промах) и 7а (точка с нуля +
# расстояние между прямыми). Отдельный запускатель, а не ветка в run_lad.sh: тот сейчас держит
# работающие прогоны и ожидателей, и править его файл на ходу нельзя — bash читает скрипт по мере
# выполнения. Трейнеры — отдельные файлы, собранные make_point.py (md5 в NOTES.md).
#
# Обе ступени строятся НА СТУПЕНИ 4 (перенос, 818 эпох), а не на 5: вопрос точки — «чего стоит угол»,
# и он чист при равном бюджете. Коэффициенты назначены правилом «член точки тянет ствол на пятую часть
# от направления», замерены probe_point_weight.py 31.10: 3.7 для якоря, 0.13 для точки с нуля.
#
# Вызов: ./run_pt.sh <UUID карты> <7|7a> <зерно> [PID, за которым ждать]
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DATA=/home/levos/experiments/data_direction_cutnet
INIT=/home/levos/experiments/2026-10-24_direction_v23/checkpoints/best_dir_v23_s0.pt
U=$1; RUNG=$2; SEED=$3; WAIT=${4:-0}
case "$RUNG" in
  7)  TAG=lad_pt_s$SEED;      SCRIPT=train_dir_lad_pt.py;      PW=3.7 ;;
  7a) TAG=lad_ptnaive_s$SEED; SCRIPT=train_dir_lad_ptnaive.py; PW=0.13 ;;
  *)  echo "неизвестная ступень: $RUNG"; exit 2 ;;
esac
if [ "$WAIT" != "0" ]; then
  while [ -d "/proc/$WAIT" ]; do sleep 60; done
  sleep 60
fi
echo "$(date +%F" "%H:%M) старт $TAG на $U: ступень $RUNG, 818 эпох, вес точки $PW, данные $DATA"
CUDA_VISIBLE_DEVICES="$U" python3 "$SCRIPT" --tag "$TAG" --outdir "$PWD" \
    --data-dir "$DATA" --device cuda:0 --workers 2 --epochs 818 --grad-ckpt \
    --lr 1e-3 --lr-min 1e-5 --clip 1.0 --centered --norm-pen 0.1 \
    --filter fclast_L2_N3_v23_s1 --filter-thr 0.5 \
    --aux-hit 1.0 --nll --init-dir "$INIT" --point-weight "$PW" --seed "$SEED" \
    < /dev/null > "out_${TAG}.txt" 2>&1
echo "$(date +%F" "%H:%M) финиш $TAG (код $?)"
