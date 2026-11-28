"""Слепая подгонка направления с МНОЖЕСТВЕННЫМИ стартами (2026-10-28_angle_limit, третий шаг).

Повод. Второй шаг дал: от правды 0.51°, слепая 2.20°. Разрыв вчетверо означает, что ландшафт потери
многоминимумный и слепая подгонка садится не в тот минимум. Если дать ей много стартов и выбирать по
ПОТЕРЕ (правду при выборе не используем), станет видно, 2.20° — это её предел или цена одного старта.
Вопрос важен к пятнице: если слепая подгонка с перебором доходит до ~1°, то классический метод обгоняет
сеть, и это другой разговор, чем «сеть обгоняет свободную подгонку».

Старты: ось из главных компонент плюс конус вокруг неё (наклоны 3°, 8°, 20° по восьми азимутам) и обе
ориентации знака; поперечное положение в каждом старте — центр масс заряда. Выбор ответа — по минимуму
потери среди всех стартов.

Запуск: python3 fit_angle3.py [N_СОБЫТИЙ] [TAU]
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
D_ANG, D_POS = 0.05, 20.0


def sph(th, ph):
    return np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])


def qloss(r, t, r0, n, tau=TAU):
    d = r - r0
    s = d @ n
    rho = np.linalg.norm(d - s[:, None] * n[None, :], axis=1)
    dt = t - (s + K * rho) / C
    u = dt - np.quantile(dt, tau)
    return float(np.mean(np.where(u >= 0, tau * u, (tau - 1) * u)))


def basis(n):
    a = np.array([0.0, 0.0, 1.0])
    if abs(float(a @ n)) > 0.9:
        a = np.array([1.0, 0.0, 0.0])
    e1 = np.cross(n, a); e1 /= np.linalg.norm(e1)
    return e1, np.cross(n, e1)


def tilt(n, ang_deg, azi):
    """Наклон направления n на ang_deg по азимуту azi в плоскости, построенной на n."""
    e1, e2 = basis(n)
    a = np.radians(ang_deg)
    return np.cos(a) * n + np.sin(a) * (np.cos(azi) * e1 + np.sin(azi) * e2)


def fit_one(r, t, p0, n0):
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


def starts(n_pca):
    """Конус стартов вокруг оси главных компонент, оба знака."""
    out = []
    for s in (1, -1):
        base = s * n_pca
        out.append(base)
        for deg in (3.0, 8.0, 20.0):
            for azi in np.linspace(0, 2 * np.pi, 8, endpoint=False):
                out.append(tilt(base, deg, azi))
    return out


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
    print(f"событий {len(use)}; стартов на событие {len(starts(np.array([0., 0., 1.])))}; tau={TAU}",
          flush=True)

    e_best, e_one, l_best, l_truefit = [], [], [], []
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
        n_pca = vt[0] / np.linalg.norm(vt[0])
        if np.corrcoef((r - c) @ n_pca, t)[0, 1] < 0:
            n_pca = -n_pca

        res = [fit_one(r, t, c, s) for s in starts(n_pca)]
        n_sel, l_sel = min(res, key=lambda e: e[1])      # выбор ТОЛЬКО по потере, правда не используется
        e_best.append(ang(n_sel, n_true)); l_best.append(l_sel)
        e_one.append(ang(res[0][0], n_true))             # тот же единственный старт, что на втором шаге
        l_truefit.append(fit_one(r, t, r0_true, n_true)[1])
        if (k + 1) % 25 == 0:
            print(f"  {k+1}: перебор {np.median(e_best):.2f}°, один старт {np.median(e_one):.2f}°",
                  flush=True)

    def q(v, name, unit="°"):
        v = np.array(v)
        print(f"  {name:48s} медиана {np.median(v):6.2f}{unit}  68 % {np.percentile(v,68):6.2f}  "
              f"90 % {np.percentile(v,90):6.2f}")

    print("\nугловая ошибка слепой подгонки:")
    q(e_one, "один старт (как на втором шаге)")
    q(e_best, "перебор стартов, выбор по потере")
    print("\nпотеря, нс:")
    q(l_best, "в выбранном оптимуме перебора", " нс")
    q(l_truefit, "в оптимуме подгонки от правды", " нс")
    low = float(np.mean(np.array(l_best) < np.array(l_truefit) - 1e-9))
    print(f"\nдоля событий, где перебор нашёл потерю НИЖЕ, чем подгонка от правды: {low:.1%}")
    print("сеть на том же кате: 1.6°; подгонка от правды на втором шаге: 0.51°")
    np.savez("angle_limit3.npz", e_best=e_best, e_one=e_one, l_best=l_best, l_truefit=l_truefit, tau=TAU)


if __name__ == "__main__":
    main()
