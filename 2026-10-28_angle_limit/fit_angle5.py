"""Уточнение ответа СЕТИ классической подгонкой (шестой шаг, 2026-10-28_angle_limit).

Что уже известно: на хитах, которые видит сеть, слепая подгонка с перебором стартов даёт около 1.0°, а сама
сеть на тех же событиях 1.68°. Если это так, то самый дешёвый способ улучшить главное число главы — не
переобучать сеть, а взять её ответ как ОДИН старт и дать подгонке его уточнить: сеть выбирает минимум
(у неё есть априор и заряды), подгонка доводит его до оптимума времён.

Считается на одних и тех же событиях и на одних и тех же хитах (p>0.5 того же классификатора):
  1) сеть как есть;
  2) подгонка со старта от ответа сети (один старт);
  3) слепая подгонка с перебором стартов — для сверки с четвёртым шагом.

Запуск (на 62): PYTHONPATH=/home/levos/experiments/2026-10-13_direction_k4 python3 fit_angle5.py ТЕГ [N]
"""
import glob
import os
import re
import sys

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize
from torch_geometric.loader import DataLoader

sys.argv, ARGS = sys.argv[:1], sys.argv[1:]
from train_direction import (DATA_DIR, DirLoopedMPNN, STATS_PATH, add_features_21_norm,  # noqa: E402
                             append_master_vertex, filter_batch, load_signal_noise, run_batch,
                             with_k_edges)

TAG = ARGS[0]
N_EV = int(ARGS[1]) if len(ARGS) > 1 else 100
TAU = 0.15
CKPT_DIR = "/home/levos/experiments/2026-10-26_additive"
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


def ang(a, b):
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b)
    return float(np.degrees(np.arccos(np.clip(a @ b, -1, 1))))


def main():
    hdr = open(f"{CKPT_DIR}/train_{TAG}.log", encoding="utf-8").readline()
    g = lambda k, d="": (re.search(rf"{k}=(\S+)", hdr) or [None, d])[1]  # noqa: E731
    ftag, thr = g("filter"), float(g("filter_thr", "0.5"))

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
    for k, d in enumerate(use):
        d.idx = torch.tensor([k])
    print(f"событий {len(use)}; сеть {TAG}; фильтр {ftag} порог {thr}", flush=True)

    st = torch.load(STATS_PATH, weights_only=True)
    means, stds = st["means"].to(dev), st["stds"].to(dev)
    fm = load_signal_noise(ftag, dev)
    m = DirLoopedMPNN(int(g("layers")), int(g("loops")), in_ch=25 if g("centered") == "True" else 21,
                      aux_hit=float(g("aux_hit", "0")) > 0, nll=g("nll") == "True", fc=g("fc", "last"),
                      fc_period=int(g("fc_period", "0")), phys_edges=g("phys_edges") == "True").to(dev)
    m.load_state_dict(torch.load(f"{CKPT_DIR}/checkpoints/best_{TAG}.pt", map_location=dev))
    m.eval()

    n_net = {}
    keep = {}
    with torch.no_grad():
        for b in DataLoader(use, batch_size=8, shuffle=False):
            # маска фильтра — тем же способом, что в оценке: вероятности классификатора по хитам
            gph = add_features_21_norm(b.clone().to(dev), means, stds)
            x_f, ei, bh, nr = append_master_vertex(gph)
            p = F.softmax(fm(x_f, ei, nr, return_all=True, batch_hits=bh)[-1], dim=1)[:, 1]
            for j in range(b.num_graphs):
                keep[int(b.idx[j])] = (p[b.ptr[j]:b.ptr[j + 1]] > thr).numpy()
            fb, _ = filter_batch(fm, b.clone(), dev, means, stds, thr)
            if fb is None:
                continue
            bb, res = run_batch(m, fb, dev, means, stds, centered=g("centered") == "True")
            o = (res[0] if isinstance(res, tuple) else res)[-1]
            v = F.normalize(o[:, :3], dim=1).numpy().astype(np.float64)
            for j, i in enumerate(bb.idx.numpy()):
                n_net[int(i)] = v[j]
    print(f"сеть посчитана на {len(n_net)} событиях", flush=True)

    e_net, e_ref, l_net, l_ref = [], [], [], []
    for k, d in enumerate(use):
        if k not in n_net:
            continue
        x = d.x.numpy().astype(np.float64)
        mask = keep[k]
        if int(mask.sum()) < 4:
            continue
        r = x[mask][:, 2:5] * NORM_XYZ
        t = x[mask][:, 1] * NORM_T
        qw = np.clip(x[mask][:, 0], 1e-3, None)
        n_mc = d.n.view(3).numpy().astype(np.float64); n_mc /= np.linalg.norm(n_mc)
        c = (qw[:, None] * r).sum(0) / qw.sum()

        e_net.append(ang(n_net[k], n_mc))
        l_net.append(qloss(r, t, c - (c @ n_net[k]) * n_net[k], n_net[k]))
        nr_, lr_ = fit_one(r, t, c, n_net[k])
        e_ref.append(ang(nr_, n_mc)); l_ref.append(lr_)
        if (k + 1) % 25 == 0:
            print(f"  {k+1}: сеть {np.median(e_net):.2f}°, уточнённая {np.median(e_ref):.2f}°", flush=True)

    def q(v, name, unit="°"):
        v = np.array(v); v = v[np.isfinite(v)]
        print(f"  {name:48s} N={len(v):4d}  медиана {np.median(v):6.2f}{unit}  "
              f"68 % {np.percentile(v,68):6.2f}  90 % {np.percentile(v,90):6.2f}")

    print("\nугловая ошибка на хитах, которые видит сеть:")
    q(e_net, "сеть как есть")
    q(e_ref, "подгонка со старта от ответа сети")
    print("\nквантильная потеря, нс:")
    q(l_net, "в ответе сети", " нс")
    q(l_ref, "в уточнённом ответе", " нс")
    better = float(np.mean(np.array(e_ref) < np.array(e_net)))
    print(f"\nдоля событий, где уточнение улучшило угол: {better:.1%}")
    np.savez("angle_limit5.npz", e_net=e_net, e_ref=e_ref, l_net=l_net, l_ref=l_ref, tag=TAG)


if __name__ == "__main__":
    main()
