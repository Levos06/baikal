# -*- coding: utf-8 -*-
"""Почему на слабых ступенях nuatm выглядел легче: не собраны ли его истинные направления в пучок.

Если направления одного типа сосредоточены, то сеть в режиме полки (предсказывает константу) получает
на этом типе лучшую медиану просто потому, что константа к нему ближе. Проверяется распределением
истинного theta по типам и ошибкой лучшей КОНСТАНТЫ отдельно по типам.
"""
import glob
import numpy as np
import torch

d = np.load("breakdown_lad_tr_s0.npz")
want = {int(i): k for k, i in enumerate(d["eid"])}
typ, err = d["typ"], d["err"]

nv = np.full((len(typ), 3), np.nan)
for p in sorted(glob.glob("/home/levos/experiments/data_direction_cutnet/val/*.pt")):
    for e in torch.load(p, weights_only=False):
        k = want.get(int(e.eid))
        if k is not None:
            nv[k] = e.n[0].numpy()
print(f"направление найдено для {np.isfinite(nv[:, 0]).sum()} событий из {len(nv)}")

# theta считается из самого вектора n, а не из поля shard.theta: единицы поля не те, что я
# предположил (вышли сотни «градусов»), а arccos(n_z) однозначен.
th = np.degrees(np.arccos(np.clip(nv[:, 2] / np.linalg.norm(nv, axis=1), -1, 1)))
print("\nИстинное theta по типам из вектора n (градусы; 0 — по +z, 180 — по −z)")
for t, name in ((0, "nuatm"), (1, "nue2")):
    v = th[typ == t]
    v = v[np.isfinite(v)]
    print(f"  {name:>6}: q10 {np.quantile(v,0.1):6.1f}  q50 {np.median(v):6.1f}  q90 "
          f"{np.quantile(v,0.9):6.1f}  разброс(q90-q10) {np.quantile(v,0.9)-np.quantile(v,0.1):6.1f}"
          f"  событий {len(v)}")

print("\nОшибка ЛУЧШЕЙ КОНСТАНТЫ (среднее направление выборки) — то, что получает сеть на полке")
good = np.isfinite(nv[:, 0])
u = nv[good] / np.linalg.norm(nv[good], axis=1, keepdims=True)
mean_all = u.mean(0)
mean_all /= np.linalg.norm(mean_all)
for t, name in ((0, "nuatm"), (1, "nue2")):
    m = (typ[good] == t)
    ang = np.degrees(np.arccos(np.clip(u[m] @ mean_all, -1, 1)))
    print(f"  {name:>6}: медиана {np.median(ang):6.2f}°  68 % {np.quantile(ang,0.68):6.2f}°  "
          f"(константа — среднее направление ВСЕЙ выборки)")
ang_all = np.degrees(np.arccos(np.clip(u @ mean_all, -1, 1)))
print(f"  {'вся':>6}: медиана {np.median(ang_all):6.2f}°")
