"""Какой показатель преломления согласуется с данными: 1.33 (фазовый) или 1.37 (групповой)?

Повод. В признаках v2.3 время пролёта и световой конус считаются с C_WATER = 0.2254 м/нс (n = 1.33,
фазовая скорость), и аудит помечает это как открытый вопрос. Вся физика точки и угла, посчитанная 28.10,
работает на n = 1.37 (групповой): при истинных направлении и точке ранняя четверть хитов ложится на модель
с точностью 1.7 нс. Прежде чем фиксировать единый набор признаков, вопрос надо закрыть измерением.

Как. При ИСТИННЫХ направлении и точке (метки Монте-Карло) модель t = t₀ + (s + K·ρ)/c с K = √(n²−1)
даёт невязку. t₀ исключается квантилем 10 % (рассеяние только задерживает). Правильный показатель —
тот, при котором ранние хиты ложатся точнее всего: минимум ширины невязки по ранним хитам (q10–q25) и
минимум модуля её медианы по ранней четверти.

Перебираются n от 1.30 до 1.42. Обучения и карт не нужно. Запуск: python3 fit_index.py [N_СОБЫТИЙ]
"""
import glob
import os
import sys

import numpy as np
import torch

N_EV = int(sys.argv[1]) if len(sys.argv) > 1 else 400
DATA_DIR = "/home/levos/experiments/data_direction_nu"
R0_NPZ = "/home/levos/experiments/2026-10-24_track_point/r0_val.npz"
NORM_T = 1385.5889
NORM_XYZ = np.array([40.128475, 39.014675, 154.53514])
C = 0.299792458


def resid(r, t, r0, n, idx, tau=0.10):
    """Невязка модели, нс, с t₀ по квантилю tau. idx = показатель преломления."""
    k = float(np.sqrt(idx ** 2 - 1))
    d = r - r0
    s = d @ n
    rho = np.linalg.norm(d - s[:, None] * n[None, :], axis=1)
    dt = t - (s + k * rho) / C
    return dt - np.quantile(dt, tau)


def main():
    events = []
    for p in sorted(glob.glob(os.path.join(DATA_DIR, "val", "*.pt"))):
        events.extend(torch.load(p, weights_only=False))
    fixed = set(np.random.default_rng(0).choice(len(events), size=4800, replace=False).tolist())
    rest = np.array([i for i in range(len(events)) if i not in fixed])
    pick = np.sort(np.random.default_rng(21).choice(rest, size=16000, replace=False))

    def strings(xy):
        return len({(round(a / 0.03), round(c / 0.03)) for a, c in xy.tolist()})

    lab = np.load(R0_NPZ)["r0"]
    use = []
    for i in pick:
        d = events[i]
        sig = d.y.numpy() == 1
        if int(sig.sum()) > 8 and strings(d.x[d.y == 1][:, 2:4]) >= 2 and not np.isnan(lab[int(d.eid), 0]):
            use.append(d)
        if len(use) >= N_EV:
            break
    print(f"событий ката {len(use)}; истинные направление и точка из Монте-Карло", flush=True)

    hits = []
    for d in use:
        x = d.x.numpy().astype(np.float64)
        sig = d.y.numpy() == 1
        n = d.n.view(3).numpy().astype(np.float64); n /= np.linalg.norm(n)
        hits.append((x[sig][:, 2:5] * NORM_XYZ, x[sig][:, 1] * NORM_T, lab[int(d.eid)].astype(np.float64), n))

    print(f"\n{'n':>6} {'K':>6} | {'|медиана| ранней четверти':>26} {'ширина q10-q25':>16} "
          f"{'медиана по всем':>16}")
    best = []
    for idx in (1.30, 1.32, 1.33, 1.34, 1.35, 1.36, 1.37, 1.38, 1.39, 1.40, 1.42):
        early_med, width, all_med = [], [], []
        for r, t, r0, n in hits:
            u = resid(r, t, r0, n, idx)
            q10, q25 = np.percentile(u, [10, 25])
            early = u[u <= q25]
            early_med.append(abs(np.median(early)))
            width.append(q25 - q10)
            all_med.append(np.median(u))
        em, wd, am = np.median(early_med), np.median(width), np.median(all_med)
        best.append((em, idx))
        print(f"{idx:6.2f} {np.sqrt(idx**2-1):6.3f} | {em:26.2f} {wd:16.2f} {am:16.2f}")
    em, idx = min(best)
    print(f"\nлучший по |медиане| ранней четверти: n = {idx} ({em:.2f} нс)")
    print("для справки: v2.3 считает tof и конус с n = 1.33 (0.2254 м/нс), METHOD.md — с n = 1.37 (0.2188)")


if __name__ == "__main__":
    main()
