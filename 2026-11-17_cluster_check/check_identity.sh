#!/usr/bin/env bash
# Проверка ПЕРЕД запуском: всё, кроме стенда, обязано быть побитово одинаковым. Запускается НА
# кластере, печатает md5 входов и состав набора. Сравнивать с таблицей в NOTES.md.
# Если хоть одна строка разойдётся — прогон не измеряет разницу стендов и запускать его нельзя.
set -u
E=$HOME/experiments
md5sum "$PWD/train_dir_tp_k3.py" \
       "$E/2026-10-24_direction_v23/checkpoints/best_dir_v23_s0.pt" \
       "$E/2026-10-20_features_v23/checkpoints/fclast_L2_N3_v23_s1_1800.pt" \
       "$E/2026-10-20_features_v23/train_fclast_L2_N3_v23_s1.log" \
       "$E/2026-10-24_track_point/r0_train.npz" \
       "$E/2026-10-24_track_point/r0_val.npz" | sed "s|$E/||; s|$PWD/||"
echo "шардов train/val: $(ls "$E/data_direction_cutnet/train" | wc -l) / $(ls "$E/data_direction_cutnet/val" | wc -l)"
echo "байт набора: $(du -sb "$E/data_direction_cutnet" | cut -f1)"
md5sum "$E/data_direction_cutnet/train/shard_0000.pt" "$E/data_direction_cutnet/val/shard_0000.pt" | sed "s|$E/||"
CUDA_VISIBLE_DEVICES="" python3 -c "import torch;print('torch',torch.__version__,'cuda',torch.version.cuda,'cudnn',torch.backends.cudnn.version())"
nvidia-smi --query-gpu=uuid,name,driver_version,memory.used --format=csv,noheader
