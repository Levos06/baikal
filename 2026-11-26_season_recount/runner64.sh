#!/bin/bash
# Пересчёт по сезонам, машина 64: pt_tr_s0, tp_tr_s0 (K=3), tres_s0, tptres_s0
cd /home/levos/experiments/2026-11-26_season_recount
E=eval_season.py
CUDA_VISIBLE_DEVICES=0 python3 $E --script ~/experiments/2026-11-13_point_transverse/train_dir_pt_tr.py \
  --ckpt ~/experiments/2026-11-13_point_transverse/checkpoints/best_pt_tr_s0.pt \
  --data-dir ~/experiments/data_direction_cutnet --out dump_pt.npz || exit 1
CUDA_VISIBLE_DEVICES=0 python3 $E --script ~/experiments/2026-11-14_track_points/train_dir_tp_k3.py \
  --ckpt ~/experiments/2026-11-14_track_points/checkpoints/best_tp_tr_s0.pt \
  --data-dir ~/experiments/data_direction_cutnet --out dump_tp3.npz || exit 1
CUDA_VISIBLE_DEVICES=0 python3 $E --script ~/experiments/2026-11-16_tres_aux/train_dir_tres.py \
  --ckpt ~/experiments/2026-11-16_tres_aux/checkpoints/best_tres_s0.pt \
  --data-dir ~/experiments/data_direction_cutnet_tres --nll --tres --out dump_tres.npz || exit 1
CUDA_VISIBLE_DEVICES=0 python3 $E --script ~/experiments/2026-11-18_tres_plus_point/train_dir_tp_tres.py \
  --ckpt ~/experiments/2026-11-18_tres_plus_point/checkpoints/best_tptres_s0.pt \
  --data-dir ~/experiments/data_direction_cutnet_tres --tres --out dump_tptres.npz || exit 1
python3 join_parts.py dump_pt.npz dump_tp3.npz dump_tres.npz dump_tptres.npz || exit 1
echo "RUNNER64 DONE"
