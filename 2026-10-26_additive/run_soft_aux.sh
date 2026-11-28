#!/usr/bin/env bash
# Проверка: независим ли вклад мягкого порога фильтра от полки 1.7°.
# Кривые обучения 27.10 показали, что aux, σ и старт с весов выводят на одну полку 1.7°, а мягкий порог
# идёт своей кривой на 2.1°: он меняет не оптимизацию, а входные данные (выбрасывает 0.8 % событий
# вместо 4.8 % и оставляет больше хитов). Если его 0.4° независимы, пара «мягкий порог + aux» должна
# дать заметно ниже 1.7°. Критерий назван до прогона: не выше 1.5° — вклад независимый; около 1.7° —
# полка поглощает и его.
# Отдельный файл: run_add.sh, run_add_seed.sh и run_combo.sh сейчас исполняются, править их нельзя.
# Очередь: ждём, пока у предыдущего прогона существует каталог в /proc. Никаких сигналов процессам
# не шлём — только читаем состояние.
# Вызов: ./run_soft_aux.sh <UUID карты> <PID, за которым встать; 0 — сразу>
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
U=$1; WAIT=$2; TAG=add_soft_aux_s0
if [ "$WAIT" != "0" ]; then
  while [ -d "/proc/$WAIT" ]; do sleep 60; done
  sleep 60
fi
echo "$(date +%F" "%H:%M) старт $TAG на $U"
CUDA_VISIBLE_DEVICES="$U" python3 train_dir_add.py --tag "$TAG" --outdir "$PWD" \
    --data-dir /home/levos/experiments/data_direction_cut \
    --device cuda:0 --workers 2 --epochs 818 --grad-ckpt --lr 1e-3 --lr-min 1e-5 --clip 1.0 --centered \
    --norm-pen 0.1 --filter fclast_L2_N3 --filter-thr 0.01 --aux-hit 1.0 --phys-edges --seed 0 \
    < /dev/null > "out_${TAG}.txt" 2>&1
echo "$(date +%F" "%H:%M) финиш $TAG (код $?)"
