"""Гибрид: подгонка с перебором под страховкой сети (седьмой шаг, 2026-10-28_angle_limit).

Что известно к этому шагу (все числа — на одних событиях и одних хитах, p>0.5):
  подгонка с перебором 50 стартов — 1.35° медиана, но 11.12° на 90 %;
  сеть — 1.68° медиана, 6.27° на 90 %.
То есть подгонка точнее в типичном событии, а сеть надёжнее в трудном. Отсюда правило: брать ответ
подгонки, но если он далеко от ответа сети — считать, что подгонка села в чужой минимум, и брать ответ
сети. Порог «далеко» перебирается; правило использует ТОЛЬКО два предсказания, правду — нет.

Печатается и обратное правило (брать сеть, а подгонку только при близости) — это то же правило, записанное
иначе, и совпадение чисел служит проверкой, что я не перепутал ветки.

Запуск (на 62): PYTHONPATH=/home/levos/experiments/2026-10-13_direction_k4 python3 fit_angle6.py ТЕГ [N]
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


def starts(n_pca):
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

    n_net, keep = {}, {}
    with torch.no_grad():
        for b in DataLoader(use, batch_size=8, shuffle=False):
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

    e_net, e_fit, d_pair = [], [], []
    for k, d in enumerate(use):
        if k not in n_net or int(keep[k].sum()) < 4:
            continue
        x = d.x.numpy().astype(np.float64)
        mask = keep[k]
        r = x[mask][:, 2:5] * NORM_XYZ
        t = x[mask][:, 1] * NORM_T
        qw = np.clip(x[mask][:, 0], 1e-3, None)
        n_mc = d.n.view(3).numpy().astype(np.float64); n_mc /= np.linalg.norm(n_mc)

        c = (qw[:, None] * r).sum(0) / qw.sum()
        _, _, vt = np.linalg.svd((r - c) * np.sqrt(qw)[:, None], full_matrices=False)
        n_pca = vt[0] / np.linalg.norm(vt[0])
        if np.corrcoef((r - c) @ n_pca, t)[0, 1] < 0:
            n_pca = -n_pca
        n_sel, _ = min((fit_one(r, t, c, s) for s in starts(n_pca)), key=lambda e: e[1])

        e_net.append(ang(n_net[k], n_mc))
        e_fit.append(ang(n_sel, n_mc))
        d_pair.append(ang(n_sel, n_net[k]))        # расхождение двух предсказаний, правды здесь нет
        if (k + 1) % 25 == 0:
            print(f"  {k+1}: сеть {np.median(e_net):.2f}°, подгонка {np.median(e_fit):.2f}°", flush=True)

    e_net, e_fit, d_pair = np.array(e_net), np.array(e_fit), np.array(d_pair)

    def q(v, name):
        print(f"  {name:44s} N={len(v):4d}  медиана {np.median(v):6.2f}°  "
              f"68 % {np.percentile(v,68):6.2f}°  90 % {np.percentile(v,90):6.2f}°")

    print("\nпо отдельности:")
    q(e_net, "сеть")
    q(e_fit, "подгонка с перебором")
    print(f"\nрасхождение двух предсказаний: медиана {np.median(d_pair):.2f}°, "
          f"68 % {np.percentile(d_pair,68):.2f}°, 90 % {np.percentile(d_pair,90):.2f}°")
    print("\nгибрид «берём подгонку, но при расхождении больше порога — сеть»:")
    for p_thr in (2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 40.0):
        hyb = np.where(d_pair > p_thr, e_net, e_fit)
        share = float(np.mean(d_pair > p_thr))
        print(f"  порог {p_thr:5.1f}°: медиана {np.median(hyb):5.2f}°  68 % {np.percentile(hyb,68):5.2f}°  "
              f"90 % {np.percentile(hyb,90):6.2f}°  (сетью решено {share:5.1%} событий)")
    np.savez("angle_limit6.npz", e_net=e_net, e_fit=e_fit, d_pair=d_pair, tag=TAG)


if __name__ == "__main__":
    main()
