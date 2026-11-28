#!/usr/bin/env bash
# Контроль с бессмысленной поточечной целью (заказ Льва 21.11.2026: «1 ставь на одну карту и 2 на вторую»).
# Отвечает на вопрос, оставленный карточкой 2026-11-16_tres_aux: не отделено «Tres полезен как
# геометрическая подсказка» от «любая плотная поточечная задача помогает».
#
# Побитовая копия пускателя run_tres.sh (прогон tres_s0 = 1.1546 по среднему последних 60), в которой
# изменены ровно: имя скрипта (train_dir_tres_sham.py = копия train_dir_tres.py + 4 правки: ключ
# --tres-sham, поле tres_sham в шапке, генератор перестановок, сама перестановка цели перед потерей),
# тег tres_sham_s0, флаг --tres-sham и этот заголовок. Все остальные ключи — те же, до последней цифры.
# Карта — 62 (GPU-1/c62af6ba, RTX 4080): тот же стенд, что у контроля lad_trc_s0 = 1.2039 ± 0.0049.
# Вызов: ./run_tres_sham.sh <UUID карты> <зерно> [smoke|cpusmoke]
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
DATA=/home/levos/experiments/data_direction_cutnet_tres
SCRIPT=train_dir_tres_sham.py
INIT=/home/levos/experiments/2026-10-24_direction_v23/checkpoints/best_dir_v23_s0.pt
U=$1; SEED=$2; MODE=${3:-full}
DEV=cuda:0
if [ "$MODE" = "smoke" ]; then
  TAG=smoke_tres_sham_s$SEED
  EXTRA_RUN="--epochs 3 --virtual-epoch 6 --val-size 192 --workers 0"
elif [ "$MODE" = "cpusmoke" ]; then
  TAG=cpusmoke_tres_sham_s$SEED
  EXTRA_RUN="--epochs 2 --virtual-epoch 3 --val-size 96 --workers 0"
  DEV=cpu
else
  TAG=tres_sham_s$SEED
  EXTRA_RUN="--epochs 3272 --workers 2"
fi
EXTRA="--aux-hit 1.0 --nll --init-dir $INIT --tres-weight 1.0 --tres-tau 10.0 --tres-sham $EXTRA_RUN"
echo "$(date +%F" "%H:%M) старт $TAG на $U ($DEV), режим $MODE, данные $DATA, добавки [$EXTRA]"
CUDA_VISIBLE_DEVICES="$U" python3 "$SCRIPT" --tag "$TAG" --outdir "$PWD" \
    --data-dir "$DATA" --device "$DEV" --grad-ckpt \
    --lr 1e-3 --lr-min 1e-5 --clip 1.0 --centered --norm-pen 0.1 \
    --filter fclast_L2_N3_v23_s1 --filter-thr 0.5 $EXTRA --seed "$SEED" \
    < /dev/null > "out_${TAG}.txt" 2>&1
C=$?
echo "$(date +%F" "%H:%M) финиш $TAG (код $C)"
