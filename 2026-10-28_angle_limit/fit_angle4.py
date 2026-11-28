"""Та же слепая подгонка с перебором стартов, но на хитах, которые ВИДИТ СЕТЬ (четвёртый шаг).

Повод. Третий шаг дал: перебор стартов 1.07° против 1.63° у сети. Но подгонка получала ИСТИННЫЕ сигнальные
хиты, а сеть — отфильтрованные обученным классификатором (порог 0.5): среди них есть шумовые, и шумовой хит
может прийти РАНО, то есть ровно туда, где квантильная потеря по ранней огибающей наиболее чувствительна.
Пока это не измерено, сравнение «подгонка обгоняет сеть» нечестное.

Здесь на ОДНИХ И ТЕХ ЖЕ событиях считаются обе подгонки: по истинным сигнальным хитам и по хитам с p>0.5
классификатора. Разница между ними и есть цена фильтрации, которую сеть платит, а подгонка на третьем шаге
не платила. Классификатор прогоняется на процессоре, карты не нужны.

Запуск (на 62): PYTHONPATH=/home/levos/experiments/2026-10-13_direction_k4 python3 fit_angle4.py [N] [TAU]
"""
import glob
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize
from torch_geometric.loader import DataLoader

sys.argv, ARGS = sys.argv[:1], sys.argv[1:]
from train_direction import (STATS_PATH, add_features_21_norm,  # noqa: E402
                             append_master_vertex, load_signal_noise, with_k_edges)

N_EV = int(ARGS[0]) if ARGS else 100
TAU = float(ARGS[1]) if len(ARGS) > 1 else 0.15
FILTER_TAG, THR = "fclast_L2_N3", 0.5
DATA_DIR = "/home/levos/experiments/data_direction_nu"
R0_NPZ = "/home/levos/experiments/2026-10-24_track_point/r0_val.npz"
NORM_T = 1385.5889
NORM_XYZ = np.array([40.128475, 39.014675, 154.53514])
C, N_G = 0.299792458, 1.37
K = float(np.sqrt(N_G ** 2 - 1))
D_ANG, D_POS = 0.05, 20.0
dev = torch.device("cpu")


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
    out = []
    for s in (1, -1):
        base = s * n_pca
        out.append(base)
        for deg in (3.0, 8.0, 20.0):
            for azi in np.linspace(0, 2 * np.pi, 8, endpoint=False):
                out.append(tilt(base, deg, azi))
    return out


def blind(r, t, qw):
    """Перебор стартов, выбор по потере; правда не используется нигде."""
    c = (qw[:, None] * r).sum(0) / qw.sum()
    _, _, vt = np.linalg.svd((r - c) * np.sqrt(qw)[:, None], full_matrices=False)
    n_pca = vt[0] / np.linalg.norm(vt[0])
    if np.corrcoef((r - c) @ n_pca, t)[0, 1] < 0:
        n_pca = -n_pca
    res = [fit_one(r, t, c, s) for s in starts(n_pca)]
    return min(res, key=lambda e: e[1])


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
            use.append(with_k_edges(d))
        if len(use) >= N_EV:
            break
    print(f"событий {len(use)}; фильтр {FILTER_TAG} порог {THR}; tau={TAU}", flush=True)

    st = torch.load(STATS_PATH, weights_only=True)
    means, stds = st["means"].to(dev), st["stds"].to(dev)
    fm = load_signal_noise(FILTER_TAG, dev)
    probs = []
    with torch.no_grad():
        for b in DataLoader(use, batch_size=16, shuffle=False):
            g = add_features_21_norm(b.clone().to(dev), means, stds)
            x_f, ei, bh, nr = append_master_vertex(g)
            p = F.softmax(fm(x_f, ei, nr, return_all=True, batch_hits=bh)[-1], dim=1)[:, 1]
            assert p.numel() == b.x.size(0), f"вероятностей {p.numel()}, хитов {b.x.size(0)}"
            for j in range(b.num_graphs):
                probs.append(p[b.ptr[j]:b.ptr[j + 1]].numpy())
    print("вероятности фильтра посчитаны", flush=True)

    e_true, e_pred, n_true_hits, n_pred_hits, purity = [], [], [], [], []
    for k, d in enumerate(use):
        x = d.x.numpy().astype(np.float64)
        y = d.y.numpy() == 1
        n_mc = d.n.view(3).numpy().astype(np.float64); n_mc /= np.linalg.norm(n_mc)
        for mask, box in ((y, e_true), (probs[k] > THR, e_pred)):
            if int(mask.sum()) < 4:
                box.append(np.nan)
                continue
            r = x[mask][:, 2:5] * NORM_XYZ
            t = x[mask][:, 1] * NORM_T
            qw = np.clip(x[mask][:, 0], 1e-3, None)
            nb, _ = blind(r, t, qw)
            box.append(ang(nb, n_mc))
        pm = probs[k] > THR
        n_true_hits.append(int(y.sum())); n_pred_hits.append(int(pm.sum()))
        purity.append(float((y & pm).sum() / max(int(pm.sum()), 1)))
        if (k + 1) % 25 == 0:
            print(f"  {k+1}: по правде {np.nanmedian(e_true):.2f}°, по фильтру {np.nanmedian(e_pred):.2f}°",
                  flush=True)

    def q(v, name, unit="°"):
        v = np.array(v); v = v[np.isfinite(v)]
        print(f"  {name:46s} N={len(v):4d}  медиана {np.median(v):6.2f}{unit}  "
              f"68 % {np.percentile(v,68):6.2f}  90 % {np.percentile(v,90):6.2f}")

    print("\nслепая подгонка с перебором стартов:")
    q(e_true, "на ИСТИННЫХ сигнальных хитах")
    q(e_pred, f"на хитах, которые видит сеть (p>{THR})")
    print(f"\nхитов на событие: истинных {np.median(n_true_hits):.0f}, "
          f"отобранных фильтром {np.median(n_pred_hits):.0f}; "
          f"чистота отбора (медиана) {np.median(purity):.2f}")
    print("сеть на том же кате: 1.63°")
    np.savez("angle_limit4.npz", e_true=e_true, e_pred=e_pred, n_true_hits=n_true_hits,
             n_pred_hits=n_pred_hits, purity=purity, tau=TAU)


if __name__ == "__main__":
    main()
