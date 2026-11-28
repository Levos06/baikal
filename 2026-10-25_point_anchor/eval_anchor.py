"""Насколько точка трека от головы с якорем лучше самого якоря — и чем за это заплачено в угле.

Бейзлайн, который надо побить (`2026-10-25_point_baseline`): центр масс хитов, оставленных фильтром,
даёт поперечный промах q50 19.7 м, q68 25.2 м, q90 38.7 м. Критерий был назван до прогонов: побить его
по q90, не потеряв больше 0.1° в угле. У Плотникова выигрыш головы точки над центром масс именно в хвосте.

Метрики две. Основная — поперечный промах до истинной прямой |(p − r0)×n| / |n|, как в потере и как у
Плотникова. Вторая — наименьшее расстояние между прямыми (p, n_пред) и (r0, n_ист): это та метрика, в
которой измерен прежний провалившийся прогон (50.4 м), и без неё сравнение с ним было бы не в одной шкале.
Она даёт скидку за перекос направления, поэтому как цель обучения не годится, но как отчётное число —
(«the point loss is the transverse distance to the true line»). Те же 16 000 событий val, кат по истине.
Запуск: python3 eval_anchor.py ТЕГ [ТЕГ ...]
"""
import glob
import os
import re
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

sys.argv, ARGS = sys.argv[:1], sys.argv[1:]
sys.path.insert(0, "/home/levos/experiments/2026-10-25_point_anchor")
from train_dir_anchor import (ANCHOR_SCALE, DATA_DIR, STATS_PATH, DirLoopedMPNN,  # noqa: E402
                              angle_rad, filter_batch, load_r0, load_signal_noise,
                              run_batch, transverse_miss, with_k_edges)

N_EV = 16000
dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
st = torch.load(STATS_PATH, weights_only=True)
means, stds = st["means"].to(dev), st["stds"].to(dev)
r0_tab, n_tab = load_r0("val")

events = []
for p in sorted(glob.glob(os.path.join(DATA_DIR, "val", "*.pt"))):
    events.extend(torch.load(p, weights_only=False))
fixed = set(np.random.default_rng(0).choice(len(events), size=4800, replace=False).tolist())
rest = np.array([i for i in range(len(events)) if i not in fixed])
pick = np.sort(np.random.default_rng(21).choice(rest, size=N_EV, replace=False))
ev = [with_k_edges(events[i]) for i in pick]
for k, d in enumerate(ev):
    d.idx = torch.tensor([k])
nsig = np.array([int((d.y == 1).sum()) for d in ev])
nstr = np.array([len({(round(a / 0.03), round(c / 0.03))
                      for a, c in d.x[d.y == 1][:, 2:4].tolist()}) for d in ev])
cut = (nsig > 8) & (nstr >= 2)
print(f"событий {N_EV}, в кате {cut.sum()}", flush=True)


def q(v):
    v = np.asarray(v)
    v = v[np.isfinite(v)]
    return f"q50 {np.median(v):5.1f} м, q68 {np.percentile(v, 68):5.1f} м, q90 {np.percentile(v, 90):5.1f} м"


def evaluate(tag):
    hdr = open(f"train_{tag}.log", encoding="utf-8").readline()
    g = lambda k, d="": (re.search(rf"{k}=(\S+)", hdr) or [None, d])[1]  # noqa: E731
    w = float(g("anchor_weight", "0"))
    m = DirLoopedMPNN(int(g("layers")), int(g("loops")), in_ch=25 if g("centered") == "True" else 21,
                      aux_hit=float(g("aux_hit", "0")) > 0, nll=g("nll") == "True", fc=g("fc", "last"),
                      fc_period=int(g("fc_period", "0")), phys_edges=g("phys_edges") == "True",
                      predict_point=w > 0).to(dev)
    m.load_state_dict(torch.load(f"checkpoints/best_{tag}.pt", map_location=dev))
    m.eval()
    fm = load_signal_noise(g("filter"), dev)
    thr = float(g("filter_thr", "0.5"))
    err = np.full(N_EV, np.nan)
    miss_head = np.full(N_EV, np.nan)
    miss_anchor = np.full(N_EV, np.nan)
    line_head = np.full(N_EV, np.nan)
    with torch.no_grad():
        for b in DataLoader(ev, batch_size=32, shuffle=False):
            fb, _ = filter_batch(fm, b.clone(), dev, means, stds, thr)
            if fb is None:
                continue
            bb, res = run_batch(m, fb, dev, means, stds, centered=g("centered") == "True")
            o = (res[0] if isinstance(res, tuple) else res)[-1]
            i = bb.idx.cpu().numpy()
            err[i] = torch.rad2deg(angle_rad(o[:, :3], bb.n)).cpu().numpy()
            t = r0_tab[bb.eid.cpu()].to(o.device)
            nt = n_tab[bb.eid.cpu()].to(o.device)
            good = ~torch.isnan(t[:, 0])
            if not good.any():
                continue
            ma = transverse_miss(bb.anchor[good].double(), t[good].double(), nt[good].double())
            miss_anchor[i[good.cpu().numpy()]] = ma.cpu().numpy()
            if w > 0:
                p = bb.anchor + o[:, -3:] * ANCHOR_SCALE
                mh = transverse_miss(p[good].double(), t[good].double(), nt[good].double())
                miss_head[i[good.cpu().numpy()]] = mh.cpu().numpy()
                # та же точка в прежней метрике: наименьшее расстояние между прямыми
                nd = F.normalize(o[:, :3], dim=1)
                dp = (p - t).double()
                cr = torch.linalg.cross(nd[good].double(), nt[good].double(), dim=1)
                nc = cr.norm(dim=1)
                skew = (dp[good] * cr).sum(1).abs() / nc.clamp_min(1e-9)
                para = torch.linalg.cross(dp[good], nt[good].double(), dim=1).norm(dim=1)
                ld = torch.where(nc > 1e-3, skew, para)
                line_head[i[good.cpu().numpy()]] = ld.cpu().numpy()
    c = cut & ~np.isnan(err)
    print(f"\n=== {tag} (вес точки {w}); событий в кате с предсказанием {c.sum()}")
    print(f"  угол в кате: медиана {np.median(err[c]):.2f}°")
    print(f"  якорь (центр масс):     {q(miss_anchor[c])}")
    if w > 0:
        print(f"  голова с якорем:        {q(miss_head[c])}")
        print(f"  она же, прежняя метрика (расстояние между прямыми): {q(line_head[c])}")


for t in ARGS:
    evaluate(t)
