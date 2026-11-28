#!/usr/bin/env bash
# Вспомогательная задача Tres (просьба Ивана Вячеславовича 13.11) поверх рецепта ступени 11.
# Копия run_trc.sh: отличаются только имя скрипта, тег, папка данных (шарды с полем tres) и две
# новые добавки --tres-weight / --tres-tau. Всё остальное побитово то же, чтобы сравнение с
# lad_trc_s0/s1 (1.187 / 1.192°) было парным.
# Вызов: ./run_tres.sh <UUID карты> <зерно>
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DATA=/home/levos/experiments/data_direction_cutnet_tres
SCRIPT=train_dir_tres.py
INIT=/home/levos/experiments/2026-10-24_direction_v23/checkpoints/best_dir_v23_s0.pt
U=$1; SEED=$2
TAG=tres_s$SEED; EP=3272
EXTRA="--aux-hit 1.0 --nll --init-dir $INIT --tres-weight 1.0 --tres-tau 10.0"
echo "$(date +%F" "%H:%M) старт $TAG на $U: Tres как вспомогательная задача, эпох $EP, данные $DATA, добавки [$EXTRA]"
CUDA_VISIBLE_DEVICES="$U" python3 "$SCRIPT" --tag "$TAG" --outdir "$PWD" \
    --data-dir "$DATA" --device cuda:0 --workers 2 --epochs "$EP" --grad-ckpt \
    --lr 1e-3 --lr-min 1e-5 --clip 1.0 --centered --norm-pen 0.1 \
    --filter fclast_L2_N3_v23_s1 --filter-thr 0.5 $EXTRA --seed "$SEED" \
    < /dev/null > "out_${TAG}.txt" 2>&1
C=$?
# 16.11: в исходном run_trc.sh здесь стояло `(код $?)` прямо в строке с $(date …). Подстановка
# команды выполняется РАНЬШЕ раскрытия $? и обнуляет его, поэтому там всегда печаталось «код 0»,
# даже когда python падал. Проверено: bash -c 'false; echo "$(:) $?"' даёт 0. Код снимается до echo.
echo "$(date +%F" "%H:%M) финиш $TAG (код $C)"
