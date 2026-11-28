"""Точка трека на кате по ПРЕДСКАЗАННЫМ хитам — вторая половина сравнения с Гришей Плотниковым.

Числа 26.10 по точке (`2026-10-25_point_anchor`: q50 2.6 / q68 3.8 / q90 7.7 м) посчитаны на кате по
правде, а у него кат по предсказанию (p>=0.70 на >=2 гирляндах). Для угла такая подмена стоила 0.14–0.21°
(`cut_as_plotnikov.py`), для точки была не измерена. Здесь она измеряется, и печатается q95 — у него в
карточке хвост дан как q95, а у нас был q90, то есть хвосты до сих пор сравнивались не с тем.

Обучения нет: один проход по тем же 16 000 событий val на готовых весах. Вход сети не меняется.
Запуск: python3 point_as_plotnikov.py ТЕГ [ТЕГ ...]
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
                              add_features_21_norm, angle_rad, append_master_vertex, filter_batch,
                              load_r0, load_signal_noise, run_batch, transverse_miss, with_k_edges)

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


def strings(xy):
    return len({(round(a / 0.03), round(c / 0.03)) for a, c in xy.tolist()})


nsig = np.array([int((d.y == 1).sum()) for d in ev])
nstr = np.array([strings(d.x[d.y == 1][:, 2:4]) for d in ev])
cut_true = (nsig > 8) & (nstr >= 2)


def predicted_counts(filter_tag, thrs):
    fm = load_signal_noise(filter_tag, dev)
    out = {t: (np.zeros(N_EV, int), np.zeros(N_EV, int)) for t in thrs}
    with torch.no_grad():
        for b in DataLoader(ev, batch_size=32, shuffle=False):
            g = add_features_21_norm(b.clone().to(dev), means, stds)
            x_f, ei, bh, nr = append_master_vertex(g)
            p = F.softmax(fm(x_f, ei, nr, return_all=True, batch_hits=bh)[-1], dim=1)[:, 1].cpu()
            assert p.numel() == b.x.size(0), f"вероятностей {p.numel()}, хитов {b.x.size(0)}"
            for j, d in enumerate(b.to_data_list()):
                pj = p[b.ptr[j]:b.ptr[j + 1]]
                i = int(d.idx)
                for t in thrs:
                    m = pj > t
                    out[t][0][i] = int(m.sum())
                    out[t][1][i] = strings(d.x[m][:, 2:4]) if int(m.sum()) else 0
    return out


def q(v, mask):
    v = np.asarray(v)[mask]
    v = v[np.isfinite(v)]
    if not len(v):
        return "        —"
    a = np.percentile(v, [50, 68, 90, 95])
    return f"N={len(v):5d}  q50 {a[0]:5.1f}  q68 {a[1]:5.1f}  q90 {a[2]:5.1f}  q95 {a[3]:6.1f} м"


def evaluate(tag):
    hdr = open(f"train_{tag}.log", encoding="utf-8").readline()
    g = lambda k, d="": (re.search(rf"{k}=(\S+)", hdr) or [None, d])[1]  # noqa: E731
    w = float(g("anchor_weight", "0"))
    assert w > 0, f"{tag}: в этом прогоне головы точки нет"
    m = DirLoopedMPNN(int(g("layers")), int(g("loops")), in_ch=25 if g("centered") == "True" else 21,
                      aux_hit=float(g("aux_hit", "0")) > 0, nll=g("nll") == "True", fc=g("fc", "last"),
                      fc_period=int(g("fc_period", "0")), phys_edges=g("phys_edges") == "True",
                      predict_point=True).to(dev)
    m.load_state_dict(torch.load(f"checkpoints/best_{tag}.pt", map_location=dev))
    m.eval()
    fm = load_signal_noise(g("filter"), dev)
    thr = float(g("filter_thr", "0.5"))
    err = np.full(N_EV, np.nan)
    miss_head = np.full(N_EV, np.nan)
    miss_anchor = np.full(N_EV, np.nan)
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
            gi = i[good.cpu().numpy()]
            miss_anchor[gi] = transverse_miss(bb.anchor[good].double(), t[good].double(),
                                              nt[good].double()).cpu().numpy()
            p = bb.anchor + o[:, -3:] * ANCHOR_SCALE
            miss_head[gi] = transverse_miss(p[good].double(), t[good].double(),
                                            nt[good].double()).cpu().numpy()
    have = ~np.isnan(err)
    print(f"\n=== {tag} (вес точки {w}); угол в кате по правде {np.median(err[cut_true & have]):.2f}°")
    for name, c in (("кат по правде (контроль)", cut_true), ("кат по предсказанию p>0.70", CUT70),
                    ("кат по предсказанию p>0.50", CUT50)):
        print(f"  {name}")
        print(f"    якорь (центр масс): {q(miss_anchor, c & have)}")
        print(f"    голова с якорем:    {q(miss_head, c & have)}")
    np.savez(f"point_{tag}_{N_EV}.npz", err=err, miss_head=miss_head, miss_anchor=miss_anchor,
             cut_true=cut_true, cut_p70=CUT70, cut_p50=CUT50, idx=pick)


FTAG = re.search(r"filter=(\S+)", open(f"train_{ARGS[0]}.log", encoding="utf-8").readline()).group(1)
print(f"фильтр хитов: {FTAG}; событий {N_EV}", flush=True)
cnt = predicted_counts(FTAG, (0.70, 0.50))
CUT70 = (cnt[0.70][0] >= 8) & (cnt[0.70][1] >= 2)
CUT50 = (cnt[0.50][0] >= 8) & (cnt[0.50][1] >= 2)
print(f"кат проходят: по правде {cut_true.mean():.1%}, p>0.70 {CUT70.mean():.1%}, p>0.50 {CUT50.mean():.1%}")
for t in ARGS:
    evaluate(t)
