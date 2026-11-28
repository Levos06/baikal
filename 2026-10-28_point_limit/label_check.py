"""Откуда 15 м расхождения: метки точки или подгонка (2026-10-28_point_limit, второй шаг).

Первый шаг дал неожиданное: при ИСТИННЫХ направлении и точке невязка модели времени 20.8 нс, а
наименьшие квадраты находят положение с невязкой 2.1 нс — в 10 раз лучше, но в 15 м от метки. То есть
модель времени и хиты согласованы хорошо, а метка `r0_val.npz` с ними не согласована.

Здесь проверяется, систематическое ли это расхождение. Метки переводились в систему хитов вычитанием
центра КЛАСТЕРА (`r0_наше = r0_individ − clusters_centers[channels // 288]`, METHOD.md раздел 4), и
соответствие номеров устанавливалось перебором с точностью 7–14 м. Если ошибка в этом соответствии, то
промах должен быть ПОСТОЯННЫМ внутри кластера — один и тот же вектор у всех событий кластера.

Номер кластера есть в самом файле меток (поле `cluster`). Запуск: python3 label_check.py [N_СОБЫТИЙ]
"""
import glob
import os
import sys

import numpy as np
import torch
from scipy.optimize import least_squares

N_EV = int(sys.argv[1]) if len(sys.argv) > 1 else 300
DATA_DIR = "/home/levos/experiments/data_direction_nu"
R0_NPZ = "/home/levos/experiments/2026-10-24_track_point/r0_val.npz"
NORM_T = 1385.5889
NORM_XYZ = np.array([40.128475, 39.014675, 154.53514])
C, N_G = 0.299792458, 1.37
K = float(np.sqrt(N_G ** 2 - 1))


def resid_ns(r, t, r0, n):
    d = r - r0
    s = d @ n
    rho = np.linalg.norm(d - s[:, None] * n[None, :], axis=1)
    dt = t - (s + K * rho) / C
    return dt - np.median(dt)


def fit_ls(r, t, n):
    a = np.array([0.0, 0.0, 1.0])
    if abs(float(a @ n)) > 0.9:
        a = np.array([1.0, 0.0, 0.0])
    e1 = np.cross(n, a); e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    best, cost = None, np.inf
    for q0 in (np.zeros(2), np.array([30., 0.]), np.array([-30., 0.]), np.array([0., 30.]), np.array([0., -30.])):
        out = least_squares(lambda q: resid_ns(r, t, q[0] * e1 + q[1] * e2, n), q0, method="lm", max_nfev=400)
        if out.cost < cost:
            best, cost = out.x, out.cost
    return best[0] * e1 + best[1] * e2, float(np.sqrt(2 * cost / len(t)))


def main():
    events = []
    for p in sorted(glob.glob(os.path.join(DATA_DIR, "val", "*.pt"))):
        events.extend(torch.load(p, weights_only=False))
    fixed = set(np.random.default_rng(0).choice(len(events), size=4800, replace=False).tolist())
    rest = np.array([i for i in range(len(events)) if i not in fixed])
    pick = np.sort(np.random.default_rng(21).choice(rest, size=16000, replace=False))

    d = np.load(R0_NPZ)
    lab_r0, lab_cl = d["r0"], d["cluster"]

    def strings(xy):
        return len({(round(a / 0.03), round(c / 0.03)) for a, c in xy.tolist()})

    rows = []
    for i in pick:
        e = events[i]
        eid = int(e.eid)
        if int((e.y == 1).sum()) <= 8 or strings(e.x[e.y == 1][:, 2:4]) < 2 or np.isnan(lab_r0[eid, 0]):
            continue
        x = e.x.numpy().astype(np.float64)
        sig = e.y.numpy() == 1
        r = x[sig][:, 2:5] * NORM_XYZ
        t = x[sig][:, 1] * NORM_T
        n = e.n.view(3).numpy().astype(np.float64); n /= np.linalg.norm(n)
        r0 = lab_r0[eid].astype(np.float64)
        p, rms = fit_ls(r, t, n)
        dv = p - r0
        dv = dv - (dv @ n) * n                 # только поперечная часть: вдоль трека точка не определена
        rows.append((int(lab_cl[eid]), dv, float(np.linalg.norm(dv)), rms,
                     float(np.median(np.abs(resid_ns(r, t, r0, n))))))
        if len(rows) >= N_EV:
            break

    cl = np.array([r[0] for r in rows])
    dv = np.stack([r[1] for r in rows])
    mag = np.array([r[2] for r in rows])
    rms = np.array([r[3] for r in rows])
    rlab = np.array([r[4] for r in rows])
    print(f"событий {len(rows)}; кластеров {len(np.unique(cl))}")
    print(f"невязка в оптимуме подгонки: медиана {np.median(rms):.2f} нс; "
          f"невязка при метке: медиана {np.median(rlab):.2f} нс")
    print(f"промах подгонки до метки: медиана {np.median(mag):.1f} м\n")
    print("по кластерам (вектор промаха в системе хитов, м):")
    print(f"{'кл':>4} {'событий':>8} {'|средний вектор|':>17} {'разброс вокруг него':>21} "
          f"{'средний вектор (x,y,z)':>26}")
    for c in np.unique(cl):
        m = cl == c
        mean = dv[m].mean(0)
        spread = np.median(np.linalg.norm(dv[m] - mean, axis=1))
        print(f"{c:>4} {int(m.sum()):>8} {np.linalg.norm(mean):>17.1f} {spread:>21.1f} "
              f"{str(np.round(mean, 1)):>26}")
    allmean = dv.mean(0)
    print(f"\nобщий средний вектор {np.round(allmean, 1)}, |·| {np.linalg.norm(allmean):.1f} м; "
          f"разброс вокруг него {np.median(np.linalg.norm(dv - allmean, axis=1)):.1f} м")


if __name__ == "__main__":
    main()
