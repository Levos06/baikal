#!/usr/bin/env bash
# Упирается ли 1.6° в глубину петли.
# 27.10 серия добавлений закрыта: вспомогательная потеря, голова σ и старт с весов дают одно и то же
# 1.7°, вместе 1.6°, то есть складывающихся вкладов нет и полка взята. Остался вопрос, полка чего это.
# Самый дешёвый способ спросить — увеличить число проходов петли с 3 до 5 при прочем неизменном.
# Рецепт берётся лучший из серии: кат-шарды, жёсткий фильтр 0.5, вспомогательная потеря и голова σ.
# Критерий назван ДО прогона: улучшение не меньше 0.1° (то есть 1.5° и ниже) значит, что глубина петли
# ограничивает; 1.6° или хуже значит, что дело не в ней, и искать надо в признаках и данных.
# Вызов: ./run_loops.sh <UUID карты> <число проходов>
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
U=$1; N=$2; TAG=loops_N${N}_s0
echo "$(date +%F" "%H:%M) старт $TAG на $U"
CUDA_VISIBLE_DEVICES="$U" python3 train_dir_loops.py --tag "$TAG" --outdir "$PWD" \
    --data-dir /home/levos/experiments/data_direction_cut --loops "$N" \
    --device cuda:0 --workers 2 --epochs 818 --grad-ckpt --lr 1e-3 --lr-min 1e-5 --clip 1.0 --centered \
    --norm-pen 0.1 --filter fclast_L2_N3 --filter-thr 0.5 --aux-hit 1.0 --nll --phys-edges --seed 0 \
    < /dev/null > "out_${TAG}.txt" 2>&1
echo "$(date +%F" "%H:%M) финиш $TAG (код $?)"
