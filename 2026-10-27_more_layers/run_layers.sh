#!/usr/bin/env bash
# Упирается ли 1.6° в число слоёв внутри одного прохода петли.
# 27.10 серия добавлений закрыта: вспомогательная потеря, голова σ и старт с весов дают одно и то же
# 1.7°, вместе 1.6° — полка взята, и вопрос в том, полка чего это. Ёмкость архитектуры мерится по двум
# осям: число проходов петли (его проверяет 2026-10-27_more_loops, L2xN5 на 64) и число слоёв MPNN
# внутри прохода — его проверяет этот прогон, L3xN3. Прочее не меняется: рецепт лучший из серии.
# Критерий назван ДО прогона: улучшение не меньше 0.1° (1.5° и ниже) значит, что ёмкость ограничивает;
# 1.6° или хуже значит, что не она, и вместе с L2xN5 это закрывает ось ёмкости — искать надо во входе.
# Вызов: ./run_layers.sh <UUID карты> <число слоёв>
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
U=$1; L=$2; TAG=layers_L${L}_s0
echo "$(date +%F" "%H:%M) старт $TAG на $U"
CUDA_VISIBLE_DEVICES="$U" python3 train_dir_layers.py --tag "$TAG" --outdir "$PWD" \
    --data-dir /home/levos/experiments/data_direction_cut --layers "$L" \
    --device cuda:0 --workers 2 --epochs 818 --grad-ckpt --lr 1e-3 --lr-min 1e-5 --clip 1.0 --centered \
    --norm-pen 0.1 --filter fclast_L2_N3 --filter-thr 0.5 --aux-hit 1.0 --nll --phys-edges --seed 0 \
    < /dev/null > "out_${TAG}.txt" 2>&1
echo "$(date +%F" "%H:%M) финиш $TAG (код $?)"
