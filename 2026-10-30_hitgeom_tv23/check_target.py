#!/usr/bin/env python3
"""Контроль ДО прогона: одинаково ли считается цель подсказки в линиях v1 и v2.3.

Цель (s̃ и ρ) берёт координаты хита из `batch.x[:, 2:5] * NORM_STD[1:4]`. В линии v1 признаки строит
`add_features_21_norm`, в линии v2.3 — `featurize`; если у них первые пять столбцов значат разное,
цель в новом скрипте будет считаться по мусору, а прогон молча обучится не тому. Поэтому числа
сверяются на одних и тех же событиях val до запуска.

Вызов: python3 check_target.py --line v1   /   --line v23
"""
import argparse
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from torch_geometric.utils import scatter

ap = argparse.ArgumentParser()
ap.add_argument("--line", choices=["v1", "v23"], required=True)
ap.add_argument("--val-size", type=int, default=4800)
ap.add_argument("--batch", type=int, default=48)
ap.add_argument("--device", default="cpu")
a = ap.parse_args()

if a.line == "v1":
    sys.path.insert(0, "/home/levos/experiments/2026-10-29_hit_geom")
    import train_dir_hitgeom as M
    from train_loop import add_features_21_norm
    from train_dir_hitgeom import STATS_PATH
    stats = torch.load(STATS_PATH, weights_only=True)
    means, stds = stats["means"], stats["stds"]

    def prep(b):
        return M.add_centered(add_features_21_norm(b, means, stds))
else:
    sys.path.insert(0, "/home/levos/experiments/2026-10-30_hitgeom_tv23")
    import train_dir_hgtv23 as M
    from train_sn_v23 import featurize

    def prep(b):
        return M.add_centered(featurize(b))

r0 = M.load_r0("val")
events = M.fixed_val_set(a.val_size)
ss, rr, pp = [], [], []
with torch.no_grad():
    for b in DataLoader(events, batch_size=a.batch, shuffle=False):
        batch = prep(b)
        tgt = r0[batch.eid.cpu()]
        ok = ~torch.isnan(tgt[:, 0])
        tgt = torch.nan_to_num(tgt, nan=0.0)
        m = (batch.y == 1) & ok[batch.batch]
        if not m.any():
            continue
        std = M.NORM_STD
        pos = (batch.x[:, 2:5] * std[1:4]).double()
        nh = F.normalize(batch.n.double(), dim=1)[batch.batch]
        dp = pos - tgt.double()[batch.batch]
        s = (dp * nh).sum(1)
        rho = (dp - s[:, None] * nh).norm(dim=1)
        w = m.double()
        cnt = scatter(w, batch.batch, dim=0, dim_size=batch.num_graphs, reduce="sum")
        sm = scatter(s * w, batch.batch, dim=0, dim_size=batch.num_graphs,
                     reduce="sum") / cnt.clamp_min(1.0)
        ss.append((s - sm[batch.batch])[m].numpy())
        rr.append(rho[m].numpy())
        pp.append(pos[m].numpy())

ss, rr, pp = np.concatenate(ss), np.concatenate(rr), np.concatenate(pp)
print(f"линия {a.line}: сигнальных хитов с меткой {len(ss)}")
print(f"  |s̃| медиана {np.median(np.abs(ss)):.4f} м, 68 % {np.percentile(np.abs(ss), 68):.4f} м")
print(f"  ρ   медиана {np.median(rr):.4f} м, 68 % {np.percentile(rr, 68):.4f} м")
print(f"  координаты хитов, среднее по осям: "
      f"{pp[:, 0].mean():.4f} {pp[:, 1].mean():.4f} {pp[:, 2].mean():.4f} м")
print(f"  контрольная сумма координат: {float(pp.sum()):.4f}")
