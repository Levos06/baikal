"""Длина трека для тех же 16 000 событий, на которых считался разбор по корзинам.

Повод. Иван Вячеславович 25.10: «можешь для этих двух сетей построить угловую ошибку в зависимости от
длины трека?» — про сети «фильтр без ката» и «фильтр + кат». Ошибки для них уже посчитаны
(`bins_*_16000.npz`), но длины трека в этих файлах нет, она была только в дампе метрик.

Здесь длина считается для той же выборки (индексы берутся прямо из `idx` в bins-файле, так что события
совпадают событие в событие) и тем же определением, что в `2026-10-23_metrics_for_ivan/dump_metrics.py`:
максимальное расстояние между ОМ с истинными сигнальными хитами, в метрах.

Запуск: PYTHONPATH=/home/levos/experiments/2026-10-21_soft_filter_direction python3 track_len.py
"""
import glob
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/levos/experiments/2026-10-21_soft_filter_direction")
from train_direction import DATA_DIR  # noqa: E402

BINS = "/home/levos/experiments/2026-10-13_direction_k4/bins_dir_twostage_phys_16000.npz"
OUT = "/home/levos/experiments/2026-10-25_cut_vs_length/track_len_16000.npz"
NORM = np.array([40.128475, 39.014675, 154.53514])      # метры на единицу нормированных x, y, z


def span(xyz):
    """Максимальное расстояние между модулями, м."""
    if len(xyz) < 2:
        return 0.0
    d = xyz[:, None, :] - xyz[None, :, :]
    return float(np.sqrt((d * d).sum(-1)).max())


idx = np.load(BINS)["idx"]
events = []
for p in sorted(glob.glob(os.path.join(DATA_DIR, "val", "*.pt"))):
    events.extend(torch.load(p, weights_only=False))
print(f"событий в val {len(events)}, берём {len(idx)}", flush=True)

ln = np.zeros(len(idx))
for k, i in enumerate(idx):
    d = events[int(i)]
    x = d.x.numpy()
    y = d.y.numpy()
    ln[k] = span(x[y == 1][:, 2:5] * NORM)
    if k % 4000 == 0:
        print(f"  {k}", flush=True)

np.savez(OUT, idx=idx, len_true=ln)
print(f"длина трека: медиана {np.median(ln):.0f} м, 90 % {np.quantile(ln, 0.9):.0f} м")
print("сохранено:", OUT)
