#!/usr/bin/env bash
# Ступень 6 лестницы: плотная подсказка на геометрию хита (s̃, ρ) поверх ступени 4 (перенос, 818 эпох),
# кат по предсказанию сети. Тренер — побитовая копия train_dir_hgtv23.py из 2026-10-30_hitgeom_tv23
# (md5 2900f2097d2727df10eb1679d69cc474), закрытый эксперимент не правится; отличие одно — --data-dir.
# Отдельный файл, а не ветка в run_lad.sh: bash дочитывает скрипт по ходу, а в run_lad.sh внутри
# живут ждущие очереди.
# Вызов: ./run_hg.sh <UUID карты> <зерно> <вес подсказки> [PID, за которым ждать]
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
INIT=/home/levos/experiments/2026-10-24_direction_v23/checkpoints/best_dir_v23_s0.pt
DATA=/home/levos/experiments/data_direction_cutnet
U=$1; SEED=$2; W=${3:-1.0}; WAIT=${4:-0}; TAG=lad_hg_w${W}_s${SEED}
# Ожидание освобождения карты — только чтением /proc, никаких сигналов никому не посылается.
if [ "$WAIT" != "0" ]; then
  while [ -d "/proc/$WAIT" ]; do sleep 60; done
  sleep 60
fi
echo "$(date +%F" "%H:%M) старт $TAG на $U: ступень 6, 818 эпох, вес подсказки $W, данные $DATA"
CUDA_VISIBLE_DEVICES="$U" python3 train_dir_lad_hg.py --tag "$TAG" --outdir "$PWD" \
    --data-dir "$DATA" --init-dir "$INIT" \
    --device cuda:0 --workers 2 --epochs 818 --grad-ckpt --lr 1e-3 --lr-min 1e-5 --clip 1.0 --centered \
    --norm-pen 0.1 --filter fclast_L2_N3_v23_s1 --filter-thr 0.5 --aux-hit 1.0 --nll \
    --hit-geom "$W" --seed "$SEED" < /dev/null > "out_${TAG}.txt" 2>&1
echo "$(date +%F" "%H:%M) финиш $TAG (код $?)"
