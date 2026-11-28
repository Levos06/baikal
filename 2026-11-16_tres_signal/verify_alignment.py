#!/usr/bin/env python3
"""Доказательство выравнивания шардов ката и ветки t_res — отдельно и с записью чисел в журнал.

В extract_tres.py та же проверка стоит как предохранитель (не сошлось -> выход), но её числа
не сохранялись. Здесь она прогоняется на 200 случайных событиях и печатается.
"""
import glob
import numpy as np, h5py, torch

H5 = "/home3/ivkhar/Baikal/data/normed/baikal_mc2020_multi_split_0924mid_eq_norm.h5"
f = h5py.File(H5, "r"); g = f["val"]
starts = np.asarray(g["ev_starts"]["data"][:]).reshape(-1)
data, tres, labels = g["data"]["data"], g["t_res"]["data"], g["labels"]["data"]

evs = []
for p in sorted(glob.glob("/home/levos/experiments/data_direction_cutnet/val/shard_*.pt")):
    evs += torch.load(p, map_location="cpu", weights_only=False)

rng = np.random.default_rng(1)
probe = rng.choice(len(evs), size=200, replace=False)
dx, dlab, badlen, dy = [], [], 0, 0
for i in probe:
    e = evs[int(i)]
    eid = int(np.asarray(e.eid).reshape(-1)[0])
    a, b = int(starts[eid]), int(starts[eid + 1])
    xs = np.asarray(e.x, dtype=np.float64)
    if b - a != xs.shape[0]:
        badlen += 1; continue
    dx.append(float(np.abs(np.asarray(data[a:b], dtype=np.float64) - xs).max()))
    lab = np.asarray(labels[a:b]).reshape(-1)
    dlab.append(int(np.abs(lab - np.asarray(e.lab).reshape(-1)).max()))
    dy += int(np.abs((lab != 0).astype(np.int64) - np.asarray(e.y).reshape(-1).astype(np.int64)).sum())

print(f"событий в шардах ката: {len(evs)}; проверено 200")
print(f"расхождений по числу хитов: {badlen}")
print(f"макс |Δx| по 5 колонкам:    {max(dx):.3e}")
print(f"макс |Δlab|:                {max(dlab)}")
print(f"расхождений метки y (сумма): {dy}")
print("ВЫВОД:", "выравнивание доказано" if (badlen == 0 and max(dx) < 1e-5 and max(dlab) == 0 and dy == 0)
      else "ВЫРАВНИВАНИЕ НЕ ДОКАЗАНО")
