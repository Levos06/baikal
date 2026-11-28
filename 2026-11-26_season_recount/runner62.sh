#!/bin/bash
# Пересчёт по сезонам, машина 62: контроль lad_trc_s0 и skew-lines pl_tr_s0
cd /home/levos/experiments/2026-11-26_season_recount
E=eval_season.py
CUDA_VISIBLE_DEVICES=0 python3 $E --script ~/experiments/2026-10-30_ladder_v23net/train_dir_lad.py \
  --ckpt ~/experiments/2026-10-30_ladder_v23net/checkpoints/best_lad_trc_s0.pt \
  --data-dir ~/experiments/data_direction_cutnet --nll --out dump_lad_s0.npz || exit 1
CUDA_VISIBLE_DEVICES=0 python3 $E --script ~/experiments/2026-11-11_point_linedist/train_dir_pt_ld.py \
  --ckpt ~/experiments/2026-11-11_point_linedist/checkpoints/best_pl_tr_s0.pt \
  --data-dir ~/experiments/data_direction_cutnet --out dump_pl.npz || exit 1
python3 join_parts.py dump_lad_s0.npz dump_pl.npz || exit 1
echo "RUNNER62 DONE"
