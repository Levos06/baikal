"""Метка r0 для всех событий направления: точка трека в НАШЕЙ системе координат, найденная подгонкой.

Проверено 24.10 (`match_r0.py`): абсолютную систему не восстановить (хиты центрированы по кластеру, точка в
исходном h5 — в общей системе, перебор центров не сходится), но она и не нужна. При известном направлении n
у прямой остаются три свободных числа: поперечное смещение (2) и t0. Они находятся по временам сигнальных
хитов, и после подгонки невязка 1.2 нс — уровень разброса времён в данных.

Параметризация: прямая задаётся точкой наибольшего сближения с началом координат, то есть r0 ⟂ n (так же
устроена точка в исходном h5). Для каждого события сохраняются r0 (3 числа), t0 и невязка подгонки.
События, где меньше MIN_SIG сигнальных хитов, пропускаются (метка NaN): по ним прямую не восстановить,
и в кат 8:2 они всё равно не попадают.
Запуск: python3 label_r0.py SPLIT [N_ПРОЦЕССОВ]
"""
import glob
import os
import sys
from multiprocessing import Pool

import numpy as np
import torch
from scipy.optimize import minimize

SPLIT = sys.argv[1] if len(sys.argv) > 1 else "val"
NPROC = int(sys.argv[2]) if len(sys.argv) > 2 else 10
DATA = "/home/levos/experiments/data_direction_nu"
OUT = "/home/levos/experiments/2026-10-24_track_point/labels"
NORM_T, NORM_XYZ = 1385.5889, np.array([40.128475, 39.014675, 154.53514])
C, N_G = 0.299792458, 1.37
K = float(np.sqrt(N_G ** 2 - 1))
MIN_SIG = 6


def fit_event(r, t, n):
    """Поперечное положение прямой и t0 по временам сигнальных хитов. Возвращает r0 (⟂ n), t0, невязку."""
    a = np.array([0.0, 0.0, 1.0])
    if abs(float(a @ n)) > 0.9:
        a = np.array([1.0, 0.0, 0.0])
    e1 = np.cross(n, a); e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    z = r @ n
    p = np.stack([r @ e1, r @ e2], 1)

    def resid(q):
        rho = np.linalg.norm(p - q, axis=1)
        pr = (z + K * rho) / C
        return np.median(np.abs((t - t.mean()) - (pr - pr.mean())))

    q0 = p.mean(0)
    best = min(((resid(q0 + d), q0 + d) for d in (np.array([u, v]) for u in (-120., -40., 0., 40., 120.)
                                                  for v in (-120., -40., 0., 40., 120.))), key=lambda e: e[0])
    out = minimize(lambda q: resid(np.asarray(q)), best[1], method="Nelder-Mead",
                   options=dict(maxiter=600, xatol=0.3, fatol=0.02))
    q = np.asarray(out.x)
    r0 = q[0] * e1 + q[1] * e2                       # точка на прямой, перпендикулярная n
    rho = np.linalg.norm(p - q, axis=1)
    t0 = float(np.mean(t - (z + K * rho) / C))       # сдвиг времени события
    return r0, t0, float(out.fun)


def do_shard(path):
    ev = torch.load(path, weights_only=False)
    R0 = np.full((len(ev), 3), np.nan, dtype=np.float32)
    T0 = np.full(len(ev), np.nan, dtype=np.float32)
    RES = np.full(len(ev), np.nan, dtype=np.float32)
    for i, d in enumerate(ev):
        y = d.y.numpy()
        if int(y.sum()) < MIN_SIG:
            continue
        x = d.x.numpy().astype(np.float64)[y == 1]
        n = d.n.view(3).numpy().astype(np.float64)
        n = n / np.linalg.norm(n)
        try:
            r0, t0, res = fit_event(x[:, 2:5] * NORM_XYZ, x[:, 1] * NORM_T, n)
        except Exception:
            continue
        R0[i], T0[i], RES[i] = r0, t0, res
    name = os.path.basename(path).replace(".pt", ".npz")
    np.savez(f"{OUT}/{SPLIT}_{name}", r0=R0, t0=T0, res=RES)
    ok = ~np.isnan(RES)
    return (os.path.basename(path), len(ev), int(ok.sum()),
            float(np.median(RES[ok])) if ok.any() else float("nan"))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    shards = sorted(glob.glob(f"{DATA}/{SPLIT}/*.pt"))
    print(f"{SPLIT}: шардов {len(shards)}, процессов {NPROC}", flush=True)
    tot, fitted, med = 0, 0, []
    with Pool(NPROC) as pool:
        for nm, n_ev, n_ok, m in pool.imap_unordered(do_shard, shards):
            tot += n_ev; fitted += n_ok; med.append(m)
            print(f"  {nm}: событий {n_ev}, размечено {n_ok} ({n_ok / n_ev:.0%}), "
                  f"медиана невязки {m:.2f} нс", flush=True)
    print(f"итого: {fitted} из {tot} ({fitted / tot:.0%}), медиана невязки по шардам "
          f"{np.nanmedian(med):.2f} нс")
