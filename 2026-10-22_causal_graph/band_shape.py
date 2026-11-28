"""Где внутри причинной полосы сидят сигнальные пары, и нужна ли полосе асимметрия.

Повод — разбор Льва 22.10: если точку испускания не фиксировать, а минимизировать по ней время прихода,
принцип Ферма сам даёт черенковский угол, и формула c·t = x + √(n²−1)·ρ оказывается НИЖНЕЙ границей:
прямой свет приходит ровно в неё, рассеянный — позже. Значит условие физически одностороннее, а моя полоса
|c·Δt − n·Δr| ≤ √(n²−1)|Δr_⊥| симметрична. Здесь это проверяется на данных.

Для каждой пары хитов при ИСТИННОМ направлении считается
    u = (c·Δt − n·Δr) / (√(n_g²−1)·|Δr_⊥|)
— положение внутри полосы: |u| ≤ 1 это и есть нынешнее условие. Печатаются квантили u отдельно для пар
сигнал-сигнал и для пар с шумом, и доли прошедших при симметричном окне и при сдвинутых границах.
Запуск: python3 band_shape.py N_СОБЫТИЙ
"""
import glob
import sys

import numpy as np
import torch

N_EV = int(sys.argv[1]) if len(sys.argv) > 1 else 400
C = 0.299792458
N_G = 1.37
K = float(np.sqrt(N_G ** 2 - 1))
NORM = (1385.5889, 40.128475, 39.014675, 154.53514)
DATA = "/home/levos/experiments/data_direction_nu/val"
dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def main():
    shards = sorted(glob.glob(f"{DATA}/*.pt"))
    per = max(1, -(-N_EV // len(shards)))
    ev = []
    for p in shards:
        ev.extend(torch.load(p, weights_only=False)[:per])
    ev = ev[:N_EV]
    US, UN, TOL_S, TOL_N = [], [], [], []
    for e in ev:
        x = e.x.numpy().astype(np.float64)
        y = e.y.numpy().astype(np.int64)
        if len(y) < 3:
            continue
        t = torch.tensor(x[:, 1] * NORM[0], dtype=torch.float64, device=dev)
        r = torch.tensor(x[:, 2:5] * np.array(NORM[1:]), dtype=torch.float64, device=dev)
        n = e.n.view(3).to(dev).double(); n = n / n.norm()
        dt = t[None, :] - t[:, None]
        dr = r[None, :, :] - r[:, None, :]
        proj = dr @ n
        perp = ((dr ** 2).sum(-1) - proj ** 2).clamp(min=0).sqrt()
        num = C * dt - proj                       # числитель: насколько пара «не на фронте»
        den = K * perp
        iu = torch.triu_indices(len(y), len(y), offset=1, device=dev)
        u = (num[iu[0], iu[1]] / den[iu[0], iu[1]].clamp(min=1e-9)).cpu().numpy()
        tol = ((num.abs() - den)[iu[0], iu[1]] / C).cpu().numpy()   # запас по времени, нс (минус = внутри)
        yi, yj = y[iu[0].cpu().numpy()], y[iu[1].cpu().numpy()]
        sig = (yi == 1) & (yj == 1)
        US.append(u[sig]); UN.append(u[~sig]); TOL_S.append(tol[sig]); TOL_N.append(tol[~sig])
    us, un = np.concatenate(US), np.concatenate(UN)
    ts, tn = np.concatenate(TOL_S), np.concatenate(TOL_N)
    print(f"событий {len(ev)}; пар сигнал-сигнал {len(us):,}, пар с шумом {len(un):,}".replace(",", " "))
    print("\nПоложение внутри полосы u = (c·Δt − n·Δr) / (√(n²−1)|Δr⊥|); |u| ≤ 1 — нынешнее условие")
    print(f"  {'квантиль':12s}" + "".join(f"{q:>9}%" for q in (1, 5, 25, 50, 75, 95, 99)))
    for nm, a in (("сигнал", us), ("с шумом", un)):
        print(f"  {nm:12s}" + "".join(f"{np.quantile(a, q / 100):10.2f}" for q in (1, 5, 25, 50, 75, 95, 99)))
    print("\nДоля пар, проходящих окно (сигнал / с шумом):")
    for lo, hi, nm in ((-1, 1, "симметричное |u| ≤ 1 (сейчас)"), (-1, 3, "позже разрешено: −1 ≤ u ≤ 3"),
                       (-1, 1e9, "любое запаздывание: u ≥ −1"), (-0.5, 1e9, "строже по опережению: u ≥ −0.5"),
                       (-0.2, 1e9, "ещё строже: u ≥ −0.2"), (-1, 0.5, "сдвинутое: −1 ≤ u ≤ 0.5")):
        f = lambda a: float(((a >= lo) & (a <= hi)).mean())  # noqa: E731
        print(f"  {nm:34s} {f(us):.3f} / {f(un):.3f}")
    print("\nЗапас по времени |c·Δt − n·Δr| − √(n²−1)|Δr⊥|, делённый на c (нс; минус — внутри полосы):")
    print(f"  {'квантиль':12s}" + "".join(f"{q:>9}%" for q in (50, 90, 95, 99, 100)))
    for nm, a in (("сигнал", ts), ("с шумом", tn)):
        print(f"  {nm:12s}" + "".join(f"{np.quantile(a, q / 100):10.1f}" for q in (50, 90, 95, 99, 100)))


if __name__ == "__main__":
    main()
