#!/usr/bin/env python3
"""Разбор по классам сигнальных хитов: черенковские трековые (lab<0) против каскадных (lab>0).

Повод: в общем прогоне eta^2 оказалась почти нулевой, а распределения |t_res| у двух сигнальных
классов различаются в десятки раз (sd 1.2 нс против 57). Значит «сигнальные хиты» — не один
объект, и предсказуемость надо считать по классам отдельно.
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

d = np.load("tres_val.npz")
tres, lab, ev = d["tres"], d["lab"], d["ev_i"]
q, t, x, y, z, nhit = d["q"], d["t"], d["x"], d["y"], d["z"], d["nhit"]

ne = int(ev.max()) + 1
sumq = np.bincount(ev, weights=np.maximum(q, 0.0), minlength=ne) + 1e-9
cx = np.bincount(ev, weights=np.maximum(q, 0)*x, minlength=ne)/sumq
cy = np.bincount(ev, weights=np.maximum(q, 0)*y, minlength=ne)/sumq
cz = np.bincount(ev, weights=np.maximum(q, 0)*z, minlength=ne)/sumq
tmin = np.full(ne, np.inf); np.minimum.at(tmin, ev, t)
tmax = np.full(ne, -np.inf); np.maximum.at(tmax, ev, t)
F_HIT = np.column_stack([q, t, x, y, z])
F_EV = np.column_stack([q, t, x, y, z, t-tmin[ev], tmax[ev]-t, tmax[ev]-tmin[ev], nhit.astype(float),
                        x-cx[ev], y-cy[ev], z-cz[ev],
                        np.sqrt((x-cx[ev])**2+(y-cy[ev])**2+(z-cz[ev])**2), sumq[ev]])
rng = np.random.default_rng(0); te = (rng.random(ne) < 0.3)[ev]

def r2(F, target, mask, label):
    Xtr, ytr, Xte, yte = F[mask & ~te], target[mask & ~te], F[mask & te], target[mask & te]
    m = HistGradientBoostingRegressor(max_iter=300, early_stopping=True, random_state=0).fit(Xtr, ytr)
    s = 1.0 - ((yte - m.predict(Xte))**2).sum() / ((yte - yte.mean())**2).sum()
    print(f"    {label:34s} R^2 = {s:7.4f}  sd цели {yte.std():7.2f} нс  хитов {mask.sum()}")
    return s

for name, mask in (("черенковские трековые (lab<0)", lab < 0),
                   ("каскадные (lab>0)", lab > 0),
                   ("шумовые (lab=0)", lab == 0)):
    print(f"\n-- {name}: доля {100*mask.mean():.1f} % --")
    h = r2(F_HIT, tres, mask, "по одному хиту")
    e = r2(F_EV, tres, mask, "хит + окружение")
    print(f"    {'РАЗРЫВ':34s}       {e-h:7.4f}")

print("\n-- доля дисперсии сигнальных хитов, сидящая в каскадных --")
sig = lab != 0
v = tres[sig]; ss = ((v - v.mean())**2).sum()
for nm, m in (("трековые", lab[sig] < 0), ("каскадные", lab[sig] > 0)):
    print(f"    {nm:12s} {100*((v[m]-v.mean())**2).sum()/ss:5.1f} %  (хитов {100*m.mean():.1f} %)")
