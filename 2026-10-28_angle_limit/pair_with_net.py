"""Попарная сверка: медиана сети на ТЕХ ЖЕ событиях, на которых считалась подгонка (пятый шаг).

Числа 1.07° (подгонка) и 1.63° (сеть) посчитаны на разных выборках: подгонка — на первых 100 событиях ката
с метками точки, сеть — на всех 2566 событиях ката из 16 000. Сравнивать их напрямую нельзя: 100 событий
могут оказаться легче или тяжелее средних. Здесь выбор событий воспроизводится ровно тем же кодом, что в
fit_angle3/4, и медиана сети берётся по ним.

Запуск (на 62): PYTHONPATH=/home/levos/experiments/2026-10-13_direction_k4 python3 pair_with_net.py ТЕГ [N]
  ТЕГ — прогон, чей cutpred_{ТЕГ}_16000.npz лежит в папке оценки (там поэвентные ошибки err и idx).
"""
import glob
import os
import sys

import numpy as np
import torch

sys.argv, ARGS = sys.argv[:1], sys.argv[1:]
TAG = ARGS[0]
N_EV = int(ARGS[1]) if len(ARGS) > 1 else 100
NPZ_DIRS = ["/home/levos/experiments/2026-10-26_additive", "/home/levos/experiments/2026-10-27_cut_as_plotnikov"]
DATA_DIR = "/home/levos/experiments/data_direction_nu"
R0_NPZ = "/home/levos/experiments/2026-10-24_track_point/r0_val.npz"

events = []
for p in sorted(glob.glob(os.path.join(DATA_DIR, "val", "*.pt"))):
    events.extend(torch.load(p, weights_only=False))
fixed = set(np.random.default_rng(0).choice(len(events), size=4800, replace=False).tolist())
rest = np.array([i for i in range(len(events)) if i not in fixed])
pick = np.sort(np.random.default_rng(21).choice(rest, size=16000, replace=False))
ev = [events[i] for i in pick]


def strings(xy):
    return len({(round(a / 0.03), round(c / 0.03)) for a, c in xy.tolist()})


lab = np.load(R0_NPZ)["r0"]
pos_used, pos_cut = [], []
for j, d in enumerate(ev):
    sig = d.y.numpy() == 1
    ok = int(sig.sum()) > 8 and strings(d.x[d.y == 1][:, 2:4]) >= 2
    if ok:
        pos_cut.append(j)
    if ok and not np.isnan(lab[int(d.eid), 0]) and len(pos_used) < N_EV:
        pos_used.append(j)
pos_used, pos_cut = np.array(pos_used), np.array(pos_cut)

src = next((os.path.join(dd, f"cutpred_{TAG}_16000.npz") for dd in NPZ_DIRS
            if os.path.exists(os.path.join(dd, f"cutpred_{TAG}_16000.npz"))), None)
assert src, f"не нашёл cutpred_{TAG}_16000.npz в {NPZ_DIRS}"
z = np.load(src)
err = z["err"]
assert np.array_equal(z["idx"], pick), "выборка в npz не та же — сравнивать нельзя"

e_all = err[pos_cut]; e_all = e_all[np.isfinite(e_all)]
e_use = err[pos_used]; e_use = e_use[np.isfinite(e_use)]
print(f"сеть {TAG}: по всему кату N={len(e_all)} медиана {np.median(e_all):.2f}°; "
      f"по тем же {len(e_use)} событиям, что подгонка, медиана {np.median(e_use):.2f}° "
      f"(68 % {np.percentile(e_use,68):.2f}°)")
np.savez("pair_positions.npz", pos_used=pos_used, pos_cut=pos_cut, tag=TAG)
