#!/bin/bash
# Повтор только t_res-сетей с поутильным дампом (исправление res[-1] для tres-only модели)
cd /home/levos/experiments/2026-11-26_season_recount
E=eval_season.py
CUDA_VISIBLE_DEVICES=0 python3 $E --script ~/experiments/2026-11-16_tres_aux/train_dir_tres.py \
  --ckpt ~/experiments/2026-11-16_tres_aux/checkpoints/best_tres_s0.pt \
  --data-dir ~/experiments/data_direction_cutnet_tres --nll --tres --out dump_tres.npz || exit 1
CUDA_VISIBLE_DEVICES=0 python3 $E --script ~/experiments/2026-11-18_tres_plus_point/train_dir_tp_tres.py \
  --ckpt ~/experiments/2026-11-18_tres_plus_point/checkpoints/best_tptres_s0.pt \
  --data-dir ~/experiments/data_direction_cutnet_tres --tres --out dump_tptres.npz || exit 1
python3 join_parts.py dump_tres.npz dump_tptres.npz || exit 1
echo "RUNNER64B DONE"
