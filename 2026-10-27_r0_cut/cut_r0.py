"""Разбор прогона с точкой трека в основной потере (`train_dir_r0_cut.py`): угол и точка на тех же
16 000 событиях val, что у всех остальных прогонов, в трёх катах (по правде и по предсказанным хитам
p>0.70 / p>0.50). Обучения нет, один проход на готовых весах.

Отличия от `cut_as_plotnikov.py` (2026-10-26_additive), из которого это копия, только два:
сеть берётся из `train_dir_r0_cut` (у неё голова на 3 числа больше и флаг `predict_r0`), и кроме угла
печатается точка — поперечный промах к истинной прямой (как в 2026-10-25_point_anchor, с ним и
сравниваем) и расстояние между прямыми (то, чем считалась потеря; оно даёт скидку около трети).

Запуск из папки эксперимента: PYTHONPATH=.../2026-10-13_direction_k4 python3 cut_r0.py N_EVENTS ТЕГ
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
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_direction import DATA_DIR  # noqa: E402  полный val, а не кат-шарды: кат ставится по правде
from train_dir_r0_cut import (R0_SCALE, STATS_PATH, DirLoopedMPNN,  # noqa: E402
                              add_features_21_norm, angle_rad, append_master_vertex, filter_batch,
                              line_distance, load_r0, load_signal_noise, run_batch, with_k_edges)

N_EV, TAGS = int(ARGS[0]), ARGS[1:]
dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
st = torch.load(STATS_PATH, weights_only=True)
means, stds = st["means"].to(dev), st["stds"].to(dev)
r0_tab = load_r0("val")

events = []
for p in sorted(glob.glob(os.path.join(DATA_DIR, "val", "*.pt"))):
    events.extend(torch.load(p, weights_only=False))
fixed = set(np.random.default_rng(0).choice(len(events), size=4800, replace=False).tolist())
rest = np.array([i for i in range(len(events)) if i not in fixed])
pick = np.sort(np.random.default_rng(21).choice(rest, size=N_EV, replace=False))
ev = [with_k_edges(events[i]) for i in pick]
for k, d in enumerate(ev):
    d.idx = torch.tensor([k])

typ = np.array([int(d.typ) for d in ev])


def strings(xy):
    return len({(round(a / 0.03), round(c / 0.03)) for a, c in xy.tolist()})


nsig = np.array([int((d.y == 1).sum()) for d in ev])
nstr = np.array([strings(d.x[d.y == 1][:, 2:4]) for d in ev])
cut_true = (nsig > 8) & (nstr >= 2)


def header(tag):
    hdr = open(f"train_{tag}.log", encoding="utf-8").readline()
    return lambda k, d="": (re.search(rf"{k}=(\S+)", hdr) or [None, d])[1]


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


def transverse_miss(p, r0, n):
    """Поперечный промах до истинной прямой, метры — та же метрика, что в 2026-10-25_point_anchor."""
    return torch.linalg.cross(p - r0, n, dim=1).norm(dim=1) / n.norm(dim=1).clamp_min(1e-12)


def predict(tag):
    g = header(tag)
    w = float(g("r0_weight", "0"))
    assert w > 0, f"{tag}: в этом прогоне головы точки нет"
    m = DirLoopedMPNN(int(g("layers")), int(g("loops")), in_ch=25 if g("centered") == "True" else 21,
                      aux_hit=float(g("aux_hit", "0")) > 0, nll=g("nll") == "True", fc=g("fc", "last"),
                      fc_period=int(g("fc_period", "0")), phys_edges=g("phys_edges") == "True",
                      predict_r0=True).to(dev)
    m.load_state_dict(torch.load(f"checkpoints/best_{tag}.pt", map_location=dev))
    m.eval()
    thr = float(g("filter_thr", "0.5"))
    fm = load_signal_noise(g("filter"), dev) if g("filter", "None") != "None" else None
    err = np.full(N_EV, np.nan)
    miss = np.full(N_EV, np.nan)
    dline = np.full(N_EV, np.nan)
    with torch.no_grad():
        for b in DataLoader(ev, batch_size=32, shuffle=False):
            if fm is not None:
                b, _ = filter_batch(fm, b, dev, means, stds, thr)
                if b is None:
                    continue
            bb, res = run_batch(m, b, dev, means, stds, centered=g("centered") == "True")
            o = (res[0] if isinstance(res, tuple) else res)[-1]
            i = bb.idx.cpu().numpy()
            err[i] = torch.rad2deg(angle_rad(o[:, :3], bb.n)).cpu().numpy()
            tgt = r0_tab[bb.eid.cpu()].to(o.device)
            good = ~torch.isnan(tgt[:, 0])
            if not good.any():
                continue
            nd = F.normalize(o[:, :3], dim=1)
            raw = o[:, -3:] * R0_SCALE
            p_pred = raw - (raw * nd).sum(1, keepdim=True) * nd        # ровно как в потере
            gi = i[good.cpu().numpy()]
            miss[gi] = transverse_miss(p_pred[good].double(), tgt[good].double(),
                                       bb.n[good].double()).cpu().numpy()
            dline[gi] = line_distance(p_pred[good].double(), nd[good].double(),
                                      tgt[good].double(), bb.n[good].double()).cpu().numpy()
    return err, miss, dline, w


def qa(err, mask, name):
    e = err[mask]
    ok = ~np.isnan(e)
    if not ok.any():
        return f"  {name:34s}        —"
    q = np.quantile(e[ok], [0.5, 0.68, 0.95])
    return (f"  {name:34s} N={int(mask.sum()):6d}  доля {mask.mean():5.1%}  "
            f"q50/q68/q95 {q[0]:6.2f} / {q[1]:6.2f} / {q[2]:7.2f}°")


def qm(v, mask, name):
    v = v[mask]
    v = v[np.isfinite(v)]
    if not len(v):
        return f"    {name:22s}        —"
    a = np.percentile(v, [50, 68, 90, 95])
    return f"    {name:22s} N={len(v):5d}  q50 {a[0]:5.1f}  q68 {a[1]:5.1f}  q90 {a[2]:5.1f}  q95 {a[3]:6.1f} м"


FTAG = header(TAGS[0])("filter")
print(f"фильтр хитов: {FTAG}; событий {N_EV}", flush=True)
cnt = predicted_counts(FTAG, (0.70, 0.50))
cut_p70 = (cnt[0.70][0] >= 8) & (cnt[0.70][1] >= 2)
cut_p50 = (cnt[0.50][0] >= 8) & (cnt[0.50][1] >= 2)
print(f"кат проходят: по правде {cut_true.mean():.1%}, p>0.70 {cut_p70.mean():.1%}, "
      f"p>0.50 {cut_p50.mean():.1%}")

for tag in TAGS:
    err, miss, dline, w = predict(tag)
    np.savez(f"cutr0_{tag}_{N_EV}.npz", err=err, miss=miss, dline=dline, nsig=nsig, nstr=nstr,
             typ=typ, idx=pick, cut_true=cut_true, cut_p70=cut_p70, cut_p50=cut_p50)
    print(f"\n=== {tag} (вес точки {w})")
    print(qa(err, cut_true, "угол, кат по правде (контроль)"))
    print(qa(err, cut_p70, "угол, кат по предсказанию p>0.70"))
    print(qa(err, cut_p50, "угол, кат по предсказанию p>0.50"))
    for name, c in (("кат по правде", cut_true), ("кат p>0.70", cut_p70)):
        print(f"  точка, {name}")
        print(qm(miss, c, "поперечный промах"))
        print(qm(dline, c, "между прямыми"))
