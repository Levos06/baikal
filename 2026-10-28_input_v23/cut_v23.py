"""Медиана угла в кате 8:2 для сетей на признаках v2.3 (2026-10-28_input_v23).

Контроль — `combo_s0..s2` на v1: 1.62 / 1.65 / 1.65°, посчитанные `cut_as_plotnikov.py` на 16 000 событий
ПОЛНОГО val (`data_direction_nu`). Поэтому и здесь события берутся из полного val той же тройкой
rng(0)→4800 отложенных, rng(21)→16 000: иначе кат считался бы по другой выборке и числа было бы не с чем
сравнивать. Обучения нет, один проход на готовых весах.

Кат только по ПРАВДЕ (nsig > 8 и ≥ 2 гирлянды): по нему назван критерий в NOTES.md. Столбцы «кат по
предсказанию», нужные для сверки с Гришей Плотниковым, здесь не считаются — для вердикта оси входа они не
нужны, а вероятности фильтра в модуле v2.3 наружу не выдаются.

Запуск на 64: python3 cut_v23.py ТЕГ [ТЕГ ...]
"""
import glob
import os
import re
import sys

import numpy as np
import torch
from torch_geometric.loader import DataLoader

sys.argv, ARGS = sys.argv[:1], sys.argv[1:]
sys.path.insert(0, "/home/levos/experiments/2026-10-28_input_v23")
sys.path.insert(0, "/home/levos/experiments/2026-10-20_features_v23")
from train_dir_v23cut import (DirLoopedMPNN, angle_rad, filter_batch,  # noqa: E402
                              load_signal_noise, run_batch, with_k_edges)
from train_sn_v23 import IN_DIM  # noqa: E402

FULL_VAL = "/home/levos/experiments/data_direction_nu/val"
N_EV = 16000
dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

events = []
for p in sorted(glob.glob(os.path.join(FULL_VAL, "*.pt"))):
    events.extend(torch.load(p, weights_only=False))
fixed = set(np.random.default_rng(0).choice(len(events), size=4800, replace=False).tolist())
rest = np.array([i for i in range(len(events)) if i not in fixed])
pick = np.sort(np.random.default_rng(21).choice(rest, size=N_EV, replace=False))
ev = [with_k_edges(events[i]) for i in pick]
for k, d in enumerate(ev):
    d.idx = torch.tensor([k])


def strings(xy):
    """Число гирлянд: у x и y по 47 различных значений, шаг нормированной сетки ≈ 0.03 (METHOD.md §3)."""
    return len({(round(a / 0.03), round(c / 0.03)) for a, c in xy.tolist()})


nsig = np.array([int((d.y == 1).sum()) for d in ev])
nstr = np.array([strings(d.x[d.y == 1][:, 2:4]) for d in ev])
cut = (nsig > 8) & (nstr >= 2)
print(f"событий {N_EV}, кат по правде проходят {cut.mean():.1%}", flush=True)


def evaluate(tag):
    hdr = open(f"train_{tag}.log", encoding="utf-8").readline()
    g = lambda k, d="": (re.search(rf"{k}=(\S+)", hdr) or [None, d])[1]  # noqa: E731
    centered = g("centered") == "True"
    m = DirLoopedMPNN(int(g("layers")), int(g("loops")),
                      in_ch=IN_DIM + 4 if centered else IN_DIM,
                      aux_hit=float(g("aux_hit", "0")) > 0, nll=g("nll") == "True",
                      fc=g("fc", "last"), fc_period=int(g("fc_period", "0"))).to(dev)
    m.load_state_dict(torch.load(f"checkpoints/best_{tag}.pt", map_location=dev))
    m.eval()
    fm = load_signal_noise(g("filter"), dev)
    thr = float(g("filter_thr", "0.5"))
    err = np.full(N_EV, np.nan)
    with torch.no_grad():
        for b in DataLoader(ev, batch_size=32, shuffle=False):
            fb, _ = filter_batch(fm, b.clone(), dev, thr)
            if fb is None:
                continue
            bb, res = run_batch(m, fb, dev, centered=centered)
            o = (res[0] if isinstance(res, tuple) else res)[-1]
            err[bb.idx.cpu().numpy()] = torch.rad2deg(angle_rad(o[:, :3], bb.n)).cpu().numpy()
    have = ~np.isnan(err)
    v = err[cut & have]
    a = np.percentile(v, [50, 68, 95])
    print(f"\n=== {tag} (вход v2.3, фильтр {g('filter')} порог {thr}, зерно {g('seed')})")
    print(f"  кат по правде: N={len(v)}  q50 {a[0]:.2f}  q68 {a[1]:.2f}  q95 {a[2]:.2f}°  "
          f"без предсказания {1 - have[cut].mean():.1%}")
    np.savez(f"cut_{tag}_{N_EV}.npz", err=err, cut=cut, idx=pick)


for t in ARGS:
    evaluate(t)
