"""Предел по точке трека, честная подгонка по РАННИМ хитам (2026-10-28_point_limit, третий шаг).

Что выяснилось на шагах 1–2. При истинных направлении и точке невязка модели времени, привязанная к
10-му процентилю, такая: q10 −0.2, q25 1.7, q50 18, q90 80, q99 175 нс. Это подпись РАССЕЯНИЯ: ранняя
четверть хитов ложится на модель с точностью 1–2 нс (то самое «1.2 нс» из METHOD.md), остальные
задержаны. Значит метки и модель времени согласованы, а наименьшие квадраты по ВСЕМ сигнальным хитам
смещаются хвостом задержек — отсюда и «предел 27 м» из 2026-10-25, и мои 13 м на шаге 2.

Здесь подгонка делается по ранней огибающей: квантильная потеря ρ_τ с малым τ (рассеяние только
задерживает, поэтому ранние хиты несут геометрию). t₀ при заданном положении берётся τ-квантилем
разности, то есть исключается аналитически.

Запуск: python3 fit_envelope.py [N_СОБЫТИЙ] [TAU]
"""
import glob
import os
import sys

import numpy as np
import torch
from scipy.optimize import minimize

N_EV = int(sys.argv[1]) if len(sys.argv) > 1 else 200
TAU = float(sys.argv[2]) if len(sys.argv) > 2 else 0.15
DATA_DIR = "/home/levos/experiments/data_direction_nu"
R0_NPZ = "/home/levos/experiments/2026-10-24_track_point/r0_val.npz"
NORM_T = 1385.5889
NORM_XYZ = np.array([40.128475, 39.014675, 154.53514])
C, N_G = 0.299792458, 1.37
K = float(np.sqrt(N_G ** 2 - 1))


def basis(n):
    a = np.array([0.0, 0.0, 1.0])
    if abs(float(a @ n)) > 0.9:
        a = np.array([1.0, 0.0, 0.0])
    e1 = np.cross(n, a); e1 /= np.linalg.norm(e1)
    return e1, np.cross(n, e1)


def qloss(r, t, r0, n, tau):
    """Квантильная потеря с аналитически исключённым t₀ (нс)."""
    d = r - r0
    s = d @ n
    rho = np.linalg.norm(d - s[:, None] * n[None, :], axis=1)
    dt = t - (s + K * rho) / C
    u = dt - np.quantile(dt, tau)
    return float(np.mean(np.where(u >= 0, tau * u, (tau - 1) * u)))


def fit(r, t, n, tau):
    e1, e2 = basis(n)
    f = lambda q: qloss(r, t, q[0] * e1 + q[1] * e2, n, tau)  # noqa: E731
    grid = [np.array([u, v]) for u in (-100., -40., 0., 40., 100.) for v in (-100., -40., 0., 40., 100.)]
    q0 = min(grid, key=f)
    out = minimize(f, q0, method="Nelder-Mead", options=dict(maxiter=1200, xatol=0.05, fatol=1e-4))
    q = np.asarray(out.x)
    return q[0] * e1 + q[1] * e2, float(out.fun)


def main():
    events = []
    for p in sorted(glob.glob(os.path.join(DATA_DIR, "val", "*.pt"))):
        events.extend(torch.load(p, weights_only=False))
    fixed = set(np.random.default_rng(0).choice(len(events), size=4800, replace=False).tolist())
    rest = np.array([i for i in range(len(events)) if i not in fixed])
    pick = np.sort(np.random.default_rng(21).choice(rest, size=16000, replace=False))
    lab = np.load(R0_NPZ)["r0"]

    def strings(xy):
        return len({(round(a / 0.03), round(c / 0.03)) for a, c in xy.tolist()})

    miss, nsig = [], []
    for i in pick:
        e = events[i]
        eid = int(e.eid)
        if int((e.y == 1).sum()) <= 8 or strings(e.x[e.y == 1][:, 2:4]) < 2 or np.isnan(lab[eid, 0]):
            continue
        x = e.x.numpy().astype(np.float64)
        sig = e.y.numpy() == 1
        r = x[sig][:, 2:5] * NORM_XYZ
        t = x[sig][:, 1] * NORM_T
        n = e.n.view(3).numpy().astype(np.float64); n /= np.linalg.norm(n)
        r0 = lab[eid].astype(np.float64)
        p, _ = fit(r, t, n, TAU)
        dv = p - r0
        dv = dv - (dv @ n) * n
        miss.append(float(np.linalg.norm(dv)))
        nsig.append(int(sig.sum()))
        if len(miss) >= N_EV:
            break

    m = np.array(miss)
    print(f"событий {len(m)}, τ = {TAU}, сигнальных хитов медиана {int(np.median(nsig))}")
    print("поперечный промах подгонки до истинной точки, м:")
    for q in (50, 68, 90, 95):
        print(f"   q{q:<3d} {np.percentile(m, q):7.2f}")
    k = np.array(nsig)
    for lo, hi in ((9, 14), (15, 24), (25, 1000)):
        s = (k >= lo) & (k <= hi)
        if s.sum() > 5:
            print(f"   сигнальных хитов {lo}–{hi if hi < 1000 else '∞'}: событий {int(s.sum())}, "
                  f"медиана {np.median(m[s]):.2f} м")


if __name__ == "__main__":
    main()
