"""Угловая ошибка свободной подгонки по временам, вторая попытка (2026-10-28_angle_limit).

Отличие от fit_angle.py одно: начальный симплекс Nelder-Mead задаётся ЯВНО, шагами по смыслу координат
(0.05 рад по углам, 20 м по поперечным). В первой попытке поперечные координаты стартовали нулями, а
scipy сдвигает нулевую координату на 0.00025 — подгонка шла практически при замороженной точке, и старт
от правды выходил хуже слепого (см. NOTES.md).

Добавлено: потеря в самой правде (r0 и n из Монте-Карло). Сравнение «потеря в оптимуме против потери в
правде» и отвечает на вопрос: предпочитают ли времена истинное направление вообще.

Запуск: python3 fit_angle2.py [N_СОБЫТИЙ] [TAU]
"""
import glob
import os
import sys

import numpy as np
import torch
from scipy.optimize import minimize

N_EV = int(sys.argv[1]) if len(sys.argv) > 1 else 300
TAU = float(sys.argv[2]) if len(sys.argv) > 2 else 0.15
DATA_DIR = "/home/levos/experiments/data_direction_nu"
R0_NPZ = "/home/levos/experiments/2026-10-24_track_point/r0_val.npz"
NORM_T = 1385.5889
NORM_XYZ = np.array([40.128475, 39.014675, 154.53514])
C, N_G = 0.299792458, 1.37
K = float(np.sqrt(N_G ** 2 - 1))
D_ANG, D_POS = 0.05, 20.0        # шаги начального симплекса: радианы и метры


def sph(th, ph):
    return np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])


def pred_times(r, r0, n):
    d = r - r0
    s = d @ n
    rho = np.linalg.norm(d - s[:, None] * n[None, :], axis=1)
    return (s + K * rho) / C


def qloss(r, t, r0, n, tau=TAU):
    dt = t - pred_times(r, r0, n)
    u = dt - np.quantile(dt, tau)
    return float(np.mean(np.where(u >= 0, tau * u, (tau - 1) * u)))


def basis(n):
    a = np.array([0.0, 0.0, 1.0])
    if abs(float(a @ n)) > 0.9:
        a = np.array([1.0, 0.0, 0.0])
    e1 = np.cross(n, a); e1 /= np.linalg.norm(e1)
    return e1, np.cross(n, e1)


def fit(r, t, p0, n0):
    """Четыре параметра: два угла и две поперечные координаты в базисе, фиксированном по n0."""
    e1, e2 = basis(n0)
    v0 = np.array([float(np.arccos(np.clip(n0[2], -1, 1))), float(np.arctan2(n0[1], n0[0])),
                   float(p0 @ e1), float(p0 @ e2)])

    def f(v):
        return qloss(r, t, v[2] * e1 + v[3] * e2, sph(v[0], v[1]))

    step = np.array([D_ANG, D_ANG, D_POS, D_POS])
    simplex = np.vstack([v0] + [v0 + np.eye(4)[i] * step[i] for i in range(4)])
    out = minimize(f, v0, method="Nelder-Mead",
                   options=dict(initial_simplex=simplex, maxiter=4000, xatol=1e-3, fatol=1e-4))
    return sph(out.x[0], out.x[1]), float(out.fun)


def ang(a, b):
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b)
    return float(np.degrees(np.arccos(np.clip(a @ b, -1, 1))))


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
    print(f"событий ката взято {len(use)}; tau={TAU}, симплекс {D_ANG} рад / {D_POS} м", flush=True)

    e_start, e_blind, e_truth, l_blind, l_truth, l_true_cfg = [], [], [], [], [], []
    for k, d in enumerate(use):
        x = d.x.numpy().astype(np.float64)
        sig = d.y.numpy() == 1
        r = x[sig][:, 2:5] * NORM_XYZ
        t = x[sig][:, 1] * NORM_T
        qw = np.clip(x[sig][:, 0], 1e-3, None)
        n_true = d.n.view(3).numpy().astype(np.float64); n_true /= np.linalg.norm(n_true)
        r0_true = lab[int(d.eid)].astype(np.float64)

        c = (qw[:, None] * r).sum(0) / qw.sum()
        _, _, vt = np.linalg.svd((r - c) * np.sqrt(qw)[:, None], full_matrices=False)
        n0 = vt[0] / np.linalg.norm(vt[0])
        if np.corrcoef((r - c) @ n0, t)[0, 1] < 0:
            n0 = -n0
        e_start.append(ang(n0, n_true))

        nb, lb = fit(r, t, c, n0)
        e_blind.append(ang(nb, n_true)); l_blind.append(lb)
        nt, lt = fit(r, t, r0_true, n_true)
        e_truth.append(ang(nt, n_true)); l_truth.append(lt)
        l_true_cfg.append(qloss(r, t, r0_true, n_true))
        if (k + 1) % 50 == 0:
            print(f"  {k+1}: слепая {np.median(e_blind):.2f}°, от правды {np.median(e_truth):.2f}°",
                  flush=True)

    def q(v, name, unit="°"):
        v = np.array(v)
        print(f"  {name:46s} медиана {np.median(v):6.2f}{unit}  68 % {np.percentile(v,68):6.2f}  "
              f"90 % {np.percentile(v,90):6.2f}")

    print("\nугловая ошибка:")
    q(e_start, "старт (главные компоненты, без подгонки)")
    q(e_blind, "СЛЕПАЯ подгонка по временам (4 параметра)")
    q(e_truth, "подгонка со старта от ПРАВДЫ")
    print("\nквантильная потеря, нс:")
    q(l_true_cfg, "в самой правде (r0 и n из Монте-Карло)", " нс")
    q(l_blind, "в оптимуме слепой подгонки", " нс")
    q(l_truth, "в оптимуме подгонки от правды", " нс")
    better = float(np.mean(np.array(l_truth) < np.array(l_true_cfg) - 1e-9))
    print(f"\nдоля событий, где оптимум НИЖЕ правды: {better:.1%} — если она велика, времена не "
          f"предпочитают истинное направление")
    print("сеть на том же кате: 1.6° (комбинация aux+σ, три зерна 1.62/1.65/1.65)")
    np.savez("angle_limit2.npz", e_start=e_start, e_blind=e_blind, e_truth=e_truth,
             l_blind=l_blind, l_truth=l_truth, l_true_cfg=l_true_cfg, tau=TAU)


if __name__ == "__main__":
    main()
