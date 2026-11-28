"""Сколько даёт по УГЛУ свободная подгонка по временам хитов (2026-10-28_angle_limit).

Зачем. Про точку это уже выяснено (2026-10-28_point_limit): свободная подгонка по ранней огибающей даёт
13–16 м, а сеть 2.6 м, и противоречия нет — сеть пользуется априором и зарядами. Для угла такого числа нет,
а в пятницу прозвучит вопрос «1.6° — это близко к пределу?». Здесь считается ближайшее к ответу, что можно
посчитать без обучения: угловая ошибка подгонки, у которой свободны и направление, и положение трека.

Потеря — та же, что дала 13–16 м: квантильная ρ_τ при τ=0.15 (рассеяние только задерживает свет, поэтому
геометрию несёт ранняя огибающая), t₀ исключается τ-квантилем разности аналитически.

Два способа старта, и они отвечают на разные вопросы:
  1) СЛЕПОЙ (главный) — старт от картины хитов: ось из главных компонент положений, знак по временам.
     Это то, что свободная подгонка действительно достигает, не зная ответа.
  2) ОТ ПРАВДЫ (контроль) — старт с истинных направления и точки. Это не метод, а оценка сверху на
     информацию: насколько времена вообще фиксируют направление вблизи правды. Если и здесь ошибка
     大 (заметно больше 1.6°), значит сеть берёт угол не из времён.

Хиты берутся ИСТИННЫЕ сигнальные (как в point_limit): подгонке не мешает шум, сравнение честное в пользу
подгонки. GPU не нужен. Запуск: python3 fit_angle.py [N_СОБЫТИЙ] [TAU]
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
# колонки хита: 0 заряд, 1 время, 2 x, 3 y, 4 z; масштабы из METHOD.md, раздел 3
NORM_T = 1385.5889
NORM_XYZ = np.array([40.128475, 39.014675, 154.53514])
C, N_G = 0.299792458, 1.37
K = float(np.sqrt(N_G ** 2 - 1))


def sph(th, ph):
    """Направление по двум углам; |n| = 1 по построению, нормировка не нужна."""
    return np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])


def pred_times(r, r0, n):
    d = r - r0
    s = d @ n
    rho = np.linalg.norm(d - s[:, None] * n[None, :], axis=1)
    return (s + K * rho) / C


def qloss(r, t, r0, n, tau=TAU):
    """Квантильная потеря с аналитически исключённым t₀ (нс)."""
    dt = t - pred_times(r, r0, n)
    u = dt - np.quantile(dt, tau)
    return float(np.mean(np.where(u >= 0, tau * u, (tau - 1) * u)))


def blind_start(r, t, qw):
    """Старт без правды: ось — первая главная компонента положений (с весом заряда), знак — по временам."""
    c = (qw[:, None] * r).sum(0) / qw.sum()
    u, s, vt = np.linalg.svd((r - c) * np.sqrt(qw)[:, None], full_matrices=False)
    n = vt[0] / np.linalg.norm(vt[0])
    # знак: вдоль трека свет приходит позже, поэтому проекция должна расти со временем
    if np.corrcoef((r - c) @ n, t)[0, 1] < 0:
        n = -n
    return c, n


def fit(r, t, c, n0, basis_n):
    """Четыре параметра: два угла направления и две поперечные координаты точки в ФИКСИРОВАННОМ базисе
    (базис строится один раз по basis_n и при вращении n не меняется — иначе параметризация плывёт)."""
    a = np.array([0.0, 0.0, 1.0])
    if abs(float(a @ basis_n)) > 0.9:
        a = np.array([1.0, 0.0, 0.0])
    e1 = np.cross(basis_n, a); e1 /= np.linalg.norm(e1)
    e2 = np.cross(basis_n, e1)
    th0 = float(np.arccos(np.clip(n0[2], -1, 1)))
    ph0 = float(np.arctan2(n0[1], n0[0]))
    q10, q20 = float((c - 0) @ e1), float((c - 0) @ e2)

    def f(v):
        # точка берётся только в поперечной плоскости базиса: сдвиг вдоль трека на времена не влияет
        return qloss(r, t, (q10 + v[2]) * e1 + (q20 + v[3]) * e2, sph(v[0], v[1]))

    best, bv = np.inf, None
    for dth, dph in ((0, 0), (0.15, 0), (-0.15, 0), (0, 0.15), (0, -0.15)):
        out = minimize(f, [th0 + dth, ph0 + dph, 0.0, 0.0], method="Nelder-Mead",
                       options=dict(maxiter=2000, xatol=0.02, fatol=0.005))
        if out.fun < best:
            best, bv = float(out.fun), out.x
    return sph(bv[0], bv[1]), best


def ang(a, b):
    """Угол между направлениями, градусы."""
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
    print(f"событий ката взято {len(use)}; потеря квантильная, tau={TAU}", flush=True)

    e_blind, e_truth, e_start, l_blind, l_truth = [], [], [], [], []
    for k, d in enumerate(use):
        x = d.x.numpy().astype(np.float64)
        sig = d.y.numpy() == 1
        r = x[sig][:, 2:5] * NORM_XYZ
        t = x[sig][:, 1] * NORM_T
        qw = np.clip(x[sig][:, 0], 1e-3, None)
        n_true = d.n.view(3).numpy().astype(np.float64); n_true /= np.linalg.norm(n_true)
        r0_true = lab[int(d.eid)].astype(np.float64)

        c, n0 = blind_start(r, t, qw)
        e_start.append(ang(n0, n_true))
        nb, lb = fit(r, t, c, n0, n0)
        e_blind.append(ang(nb, n_true)); l_blind.append(lb)
        nt, lt = fit(r, t, r0_true, n_true, n_true)
        e_truth.append(ang(nt, n_true)); l_truth.append(lt)
        if (k + 1) % 50 == 0:
            print(f"  {k+1} событий: слепая медиана {np.median(e_blind):.2f}°, "
                  f"от правды {np.median(e_truth):.2f}°", flush=True)

    def q(v, name):
        v = np.array(v)
        print(f"  {name:46s} медиана {np.median(v):6.2f}°  68 % {np.percentile(v,68):6.2f}°  "
              f"90 % {np.percentile(v,90):6.2f}°")

    print("\nугловая ошибка:")
    q(e_start, "старт (главные компоненты, без подгонки)")
    q(e_blind, "СЛЕПАЯ подгонка по временам (4 параметра)")
    q(e_truth, "подгонка со старта от ПРАВДЫ (оценка сверху)")
    print(f"\nпотеря в оптимуме, нс: слепая {np.median(l_blind):.3f}, от правды {np.median(l_truth):.3f}")
    print("для сравнения: сеть на том же кате даёт 1.6° (комбинация aux+σ, три зерна 1.62/1.65/1.65)")
    np.savez("angle_limit.npz", e_start=e_start, e_blind=e_blind, e_truth=e_truth,
             l_blind=l_blind, l_truth=l_truth, tau=TAU)


if __name__ == "__main__":
    main()
