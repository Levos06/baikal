#!/usr/bin/env python3
"""Сколько в t_res дублирования, сколько геометрии, сколько рассеяния.

Три числа из карточки NOTES.md:
  1) eta^2 — доля дисперсии t_res, объяснённая меткой сигнал/шум (на сырой шкале и на шкале потери);
  2) R^2_хит против R^2_событие на СИГНАЛЬНЫХ хитах — глобальна задача или решается коротким путём;
  3) 1 - R^2_событие — пол рассеяния.

Разбиение train/test — ПО СОБЫТИЯМ: хиты одного события зависимы, разбиение по хитам протекло бы.
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

d = np.load("tres_val.npz")
tres, lab, ev = d["tres"], d["lab"], d["ev_i"]
q, t, x, y, z, nhit = d["q"], d["t"], d["x"], d["y"], d["z"], d["nhit"]
sig = lab != 0
print(f"хитов {len(tres)}, событий {ev.max()+1}, сигнальных {sig.sum()} ({100*sig.mean():.1f} %)\n")

def qs(v, name):
    p = np.percentile(v, [1, 10, 25, 50, 75, 90, 99])
    print(f"{name:28s} q01 {p[0]:8.1f} q10 {p[1]:8.1f} q25 {p[2]:7.2f} q50 {p[3]:7.2f} "
          f"q75 {p[4]:7.2f} q90 {p[5]:8.1f} q99 {p[6]:8.1f}  sd {v.std():8.1f}")

print("=== 1. РАСПРЕДЕЛЕНИЕ t_res (нс) ===")
qs(tres[sig], "сигнальные, со знаком"); qs(np.abs(tres[sig]), "сигнальные, |t_res|")
qs(tres[~sig], "шумовые, со знаком");  qs(np.abs(tres[~sig]), "шумовые, |t_res|")
trk, cas = lab < 0, lab > 0
qs(np.abs(tres[trk]), "черенковские трековые |.|"); qs(np.abs(tres[cas]), "каскадные |.|")

def loss_scale(v, tau):
    """Кусочная шкала Ивана Вячеславовича: линейно до tau, дальше логарифм, стык гладкий."""
    a = np.abs(v)
    out = np.where(a <= tau, a, tau * (1.0 + np.log(np.maximum(a, 1e-9) / tau)))
    return np.sign(v) * out

def eta2(v, cls):
    tot = ((v - v.mean()) ** 2).sum()
    within = sum(((v[cls == c] - v[cls == c].mean()) ** 2).sum() for c in np.unique(cls))
    return 1.0 - within / tot

print("\n=== 2. eta^2: доля дисперсии t_res, объяснённая классом хита ===")
cls3 = np.where(lab == 0, 0, np.where(lab < 0, 1, 2))
print(f"{'шкала':34s} {'сигнал/шум':>12s} {'три класса':>12s}")
print(f"{'сырая (нс)':34s} {eta2(tres, sig.astype(int)):12.4f} {eta2(tres, cls3):12.4f}")
for tau in (10.0, 15.0, 20.0):
    v = loss_scale(tres, tau)
    print(f"{f'потери, линейно до {tau:.0f} нс':34s} {eta2(v, sig.astype(int)):12.4f} "
          f"{eta2(v, cls3):12.4f}")

# ---- признаки ------------------------------------------------------------------------
print("\n=== 3. предсказуемость t_res ===")
order = np.argsort(ev, kind="stable")
assert (np.diff(ev) >= 0).all(), "хиты не сгруппированы по событиям"
ne = int(ev.max()) + 1
first = np.zeros(ne, np.int64); np.minimum.at(first, ev, np.arange(len(ev)))
cnt = np.bincount(ev, minlength=ne)
sumq = np.bincount(ev, weights=np.maximum(q, 0.0), minlength=ne) + 1e-9
cx = np.bincount(ev, weights=np.maximum(q, 0) * x, minlength=ne) / sumq
cy = np.bincount(ev, weights=np.maximum(q, 0) * y, minlength=ne) / sumq
cz = np.bincount(ev, weights=np.maximum(q, 0) * z, minlength=ne) / sumq
tmin = np.full(ne, np.inf); np.minimum.at(tmin, ev, t)
tmax = np.full(ne, -np.inf); np.maximum.at(tmax, ev, t)

F_HIT = np.column_stack([q, t, x, y, z])                      # ровно вход поточечной головы
F_EV = np.column_stack([
    q, t, x, y, z,
    t - tmin[ev], tmax[ev] - t, tmax[ev] - tmin[ev], nhit.astype(float),
    x - cx[ev], y - cy[ev], z - cz[ev],
    np.sqrt((x - cx[ev]) ** 2 + (y - cy[ev]) ** 2 + (z - cz[ev]) ** 2),
    sumq[ev], np.argsort(np.argsort(t + ev * 1e9)).astype(float) - first[ev].astype(float),
])

rng = np.random.default_rng(0)
is_test_ev = rng.random(ne) < 0.3
te = is_test_ev[ev]

def r2(F, target, mask, label):
    Xtr, ytr = F[mask & ~te], target[mask & ~te]
    Xte, yte = F[mask & te], target[mask & te]
    m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.1,
                                      early_stopping=True, random_state=0).fit(Xtr, ytr)
    p = m.predict(Xte)
    ss = 1.0 - ((yte - p) ** 2).sum() / ((yte - yte.mean()) ** 2).sum()
    print(f"  {label:46s} R^2 = {ss:7.4f}   (обуч. {len(ytr)}, тест {len(yte)})")
    return ss

for nm, target in (("сырая t_res", tres), ("шкала потери (tau=15 нс)", loss_scale(tres, 15.0))):
    print(f"\n-- цель: {nm} --")
    hs = r2(F_HIT, target, sig, "СИГНАЛЬНЫЕ, по одному хиту")
    es = r2(F_EV, target, sig, "СИГНАЛЬНЫЕ, хит + окружение")
    print(f"  {'РАЗРЫВ (глобальность задачи)':46s}     {es-hs:7.4f}")
    print(f"  {'пол рассеяния 1 - R^2_событие':46s}     {1-es:7.4f}")
    ha = r2(F_HIT, target, np.ones_like(sig), "ВСЕ хиты, по одному хиту  [короткий путь]")
    ea = r2(F_EV, target, np.ones_like(sig), "ВСЕ хиты, хит + окружение")
