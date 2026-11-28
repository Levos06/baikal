"""Насколько хорошо сеть предсказывает саму точку трека — и чем за это платит в угле.

Дырка, которую это закрывает: прогоны `dir_r0_w*` мерились только по угловой ошибке, а второй член потери
вводился ради расстояния между прямыми. Без этого числа нельзя сказать, есть ли вообще размен: может быть,
угол портится, а точка предсказывается хорошо, и тогда разговор другой.

Считается на тех же 16 000 событиях val, что и разбор по корзинам (тот же отбор, те же зёрна), кат по
истинной разметке. Метрики:
- угол (для сверки с таблицами);
- d — наименьшее расстояние между истинной и предсказанной прямыми, метры, та же функция `line_distance`,
  что в потере;
- для сравнения: расстояние от ИСТИННОЙ прямой до начала координат кластера (прицельный параметр). Если d
  сопоставимо с ним, сеть не предсказывает точку, а выдаёт что-то около центра.

Запуск: python3 eval_r0.py ТЕГ [ТЕГ ...]
"""
import glob
import os
import re
import sys

import numpy as np
import torch
from torch_geometric.loader import DataLoader

sys.argv, ARGS = sys.argv[:1], sys.argv[1:]
sys.path.insert(0, "/home/levos/experiments/2026-10-24_r0_loss")
from train_dir_r0 import (DATA_DIR, R0_SCALE, STATS_PATH, DirLoopedMPNN, angle_rad,  # noqa: E402
                          filter_batch, line_distance, load_r0, load_signal_noise,
                          run_batch, with_k_edges)
import torch.nn.functional as F  # noqa: E402

N_EV = 16000
dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
st = torch.load(STATS_PATH, weights_only=True)
means, stds = st["means"].to(dev), st["stds"].to(dev)
r0_val = load_r0("val")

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
print(f"событий {N_EV}, из них в кате {cut.sum()}", flush=True)

# прицельный параметр истинной прямой — к чему сравнивать расстояние между прямыми
eids = np.array([int(d.eid) for d in ev])
tgt_all, n_all = r0_val[eids], torch.stack([d.n[0] for d in ev])
имп = torch.linalg.cross(tgt_all.double(), F.normalize(n_all.double(), dim=1), dim=1).norm(dim=1).numpy()
print(f"прицельный параметр истинной прямой: медиана {np.nanmedian(имп[cut]):.0f} м в кате", flush=True)


def evaluate(tag):
    hdr = open(f"train_{tag}.log", encoding="utf-8").readline()
    g = lambda k, d="": (re.search(rf"{k}=(\S+)", hdr) or [None, d])[1]  # noqa: E731
    w = float(g("r0_weight", "0"))
    m = DirLoopedMPNN(int(g("layers")), int(g("loops")), in_ch=25 if g("centered") == "True" else 21,
                      aux_hit=float(g("aux_hit", "0")) > 0, nll=g("nll") == "True", fc=g("fc", "last"),
                      fc_period=int(g("fc_period", "0")), phys_edges=g("phys_edges") == "True",
                      predict_r0=w > 0).to(dev)
    m.load_state_dict(torch.load(f"checkpoints/best_{tag}.pt", map_location=dev))
    m.eval()
    fm = load_signal_noise(g("filter"), dev) if g("filter", "None") != "None" else None
    err, dist = np.full(N_EV, np.nan), np.full(N_EV, np.nan)
    with torch.no_grad():
        for b in DataLoader(ev, batch_size=32, shuffle=False):
            if fm is not None:
                b, _ = filter_batch(fm, b, dev, means, stds, float(g("filter_thr", "0.5")))
                if b is None:
                    continue
            bb, res = run_batch(m, b, dev, means, stds, centered=g("centered") == "True")
            o = (res[0] if isinstance(res, tuple) else res)[-1]
            i = bb.idx.cpu().numpy()
            err[i] = torch.rad2deg(angle_rad(o[:, :3], bb.n)).cpu().numpy()
            if w > 0:
                nd = F.normalize(o[:, :3], dim=1)
                raw = o[:, -3:] * R0_SCALE
                p = raw - (raw * nd).sum(1, keepdim=True) * nd
                t = r0_val[bb.eid.cpu()].to(o.device)
                good = ~torch.isnan(t[:, 0])
                d = torch.full((o.size(0),), float("nan"), device=o.device, dtype=torch.float64)
                if good.any():
                    d[good] = line_distance(p[good].double(), nd[good].double(),
                                            t[good].double(), bb.n[good].double())
                dist[i] = d.cpu().numpy()
    c = cut & ~np.isnan(err)
    print(f"\n=== {tag} (вес точки {w})")
    print(f"  угол в кате: медиана {np.median(err[c]):.2f}°")
    if w > 0:
        dc = dist[c][~np.isnan(dist[c])]
        print(f"  расстояние между прямыми в кате: медиана {np.median(dc):.1f} м, "
              f"68 % {np.percentile(dc, 68):.0f} м, 90 % {np.percentile(dc, 90):.0f} м")


for t in ARGS:
    evaluate(t)
