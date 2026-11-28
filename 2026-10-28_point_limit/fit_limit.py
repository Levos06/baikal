"""Предел по точке трека: правда ли 27 м (2026-10-28_point_limit).

Считает три вещи на одних и тех же событиях ката (см. NOTES.md):
  1) невязку модели времени при истинных направлении и точке — для +n и −n (контроль знака);
  2) подгонку поперечного положения прямой при истинном направлении наименьшими квадратами;
  3) ту же подгонку прежним способом (медиана модуля + Nelder-Mead), как в
     2026-10-25_point_baseline/fit_baseline.py, — чтобы увидеть, воспроизводится ли 27 м.

Обучения и GPU не нужно. Запуск: python3 fit_limit.py [N_СОБЫТИЙ]
"""
import glob
import os
import sys

import numpy as np
import torch
from scipy.optimize import least_squares, minimize

N_EV = int(sys.argv[1]) if len(sys.argv) > 1 else 300
DATA_DIR = "/home/levos/experiments/data_direction_nu"
R0_NPZ = "/home/levos/experiments/2026-10-24_track_point/r0_val.npz"
# колонки хита: 0 заряд, 1 время, 2 x, 3 y, 4 z (проверено по числу различных значений: у x и y их 47,
# это гирлянды, у z — 1269, это глубины ОМ). Масштабы из METHOD.md, раздел 3.
NORM_T = 1385.5889
NORM_XYZ = np.array([40.128475, 39.014675, 154.53514])
C, N_G = 0.299792458, 1.37        # м/нс в вакууме; групповой показатель воды
K = float(np.sqrt(N_G ** 2 - 1))


def pred_times(r, r0, n):
    """Модель времени прихода света от трека, нс, без t₀: s = (r−r0)·n, ρ = |(r−r0) − s·n|."""
    d = r - r0
    s = d @ n
    rho = np.linalg.norm(d - s[:, None] * n[None, :], axis=1)
    return (s + K * rho) / C


def resid_ns(r, t, r0, n):
    """Невязка модели при известных r0 и n: t₀ снимается медианой разности."""
    pr = pred_times(r, r0, n)
    dt = t - pr
    return dt - np.median(dt)


def fit_ls(r, t, n, q0_list):
    """Поперечное положение наименьшими квадратами: две степени свободы в плоскости ⟂ n."""
    a = np.array([0.0, 0.0, 1.0])
    if abs(float(a @ n)) > 0.9:
        a = np.array([1.0, 0.0, 0.0])
    e1 = np.cross(n, a); e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)

    def res(q):
        r0 = q[0] * e1 + q[1] * e2
        return resid_ns(r, t, r0, n)

    best, best_cost = None, np.inf
    for q0 in q0_list:
        out = least_squares(res, q0, method="lm", max_nfev=400)
        if out.cost < best_cost:
            best, best_cost = out.x, out.cost
    return best[0] * e1 + best[1] * e2, np.sqrt(2 * best_cost / len(t))


def fit_old(r, t, n):
    """Прежний способ из fit_baseline.py: медиана модуля разности + Nelder-Mead по сетке стартов."""
    a = np.array([0.0, 0.0, 1.0])
    if abs(float(a @ n)) > 0.9:
        a = np.array([1.0, 0.0, 0.0])
    e1 = np.cross(n, a); e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    z, p = r @ n, np.stack([r @ e1, r @ e2], 1)

    def resid(q):
        rho = np.linalg.norm(p - q, axis=1)
        pr = (z + K * rho) / C
        return np.median(np.abs((t - t.mean()) - (pr - pr.mean())))

    q0 = p.mean(0)
    grid = [q0 + np.array([u, v]) for u in (-120., -40., 0., 40., 120.) for v in (-120., -40., 0., 40., 120.)]
    best = min(((resid(q), q) for q in grid), key=lambda e: e[0])
    out = minimize(lambda q: resid(np.asarray(q)), best[1], method="Nelder-Mead",
                   options=dict(maxiter=600, xatol=0.3, fatol=0.02))
    q = np.asarray(out.x)
    return q[0] * e1 + q[1] * e2


def miss(p, r0, n):
    """Поперечный промах до истинной прямой, м."""
    return float(np.linalg.norm(np.cross(p - r0, n)) / np.linalg.norm(n))


def main():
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
    use = []
    for d in ev:
        sig = d.y.numpy() == 1
        if int(sig.sum()) > 8 and strings(d.x[d.y == 1][:, 2:4]) >= 2 and not np.isnan(lab[int(d.eid), 0]):
            use.append(d)
        if len(use) >= N_EV:
            break
    print(f"событий ката взято {len(use)} (из первых по порядку 16 000 выборки)", flush=True)

    res_p, res_m, ls_miss, ls_rms, old_miss = [], [], [], [], []
    for d in use:
        x = d.x.numpy().astype(np.float64)
        sig = d.y.numpy() == 1
        r = x[sig][:, 2:5] * NORM_XYZ
        t = x[sig][:, 1] * NORM_T
        n = d.n.view(3).numpy().astype(np.float64); n /= np.linalg.norm(n)
        r0 = lab[int(d.eid)].astype(np.float64)
        res_p.append(np.median(np.abs(resid_ns(r, t, r0, n))))
        res_m.append(np.median(np.abs(resid_ns(r, t, r0, -n))))
        p_ls, rms = fit_ls(r, t, n, [np.zeros(2), np.array([30., 0.]), np.array([-30., 0.]),
                                     np.array([0., 30.]), np.array([0., -30.])])
        ls_miss.append(miss(p_ls, r0, n))
        ls_rms.append(rms)
        old_miss.append(miss(fit_old(r, t, n), r0, n))

    def q(v, name, unit):
        v = np.array(v)
        print(f"  {name:52s} медиана {np.median(v):7.2f} {unit}  68 % {np.percentile(v,68):7.2f}  "
              f"90 % {np.percentile(v,90):7.2f}")

    print("\n1. невязка модели времени при ИСТИННЫХ направлении и точке (контроль знака):")
    q(res_p, "знак +n", "нс")
    q(res_m, "знак −n", "нс")
    print("\n2. подгонка поперечного положения, наименьшие квадраты (истинное n, истинные сигнальные хиты):")
    q(ls_miss, "поперечный промах до истинной прямой", "м")
    q(ls_rms, "невязка времени в найденном оптимуме", "нс")
    print("\n3. прежний способ (медиана модуля + Nelder-Mead), для сверки с 27 м из 2026-10-25:")
    q(old_miss, "поперечный промах до истинной прямой", "м")


if __name__ == "__main__":
    main()
