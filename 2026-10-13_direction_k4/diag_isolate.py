"""Изоляция причины (13.10). На чистых событиях формула «ковариация положение×время» даёт
медиану ~11°, а графовая сеть стоит на 44° даже со штрафом за длину выхода.

E0: крошечная MLP на трёх числах этой ковариации, угловая потеря и Adam — ТЕ ЖЕ функции,
    что в обучении. Не учится — ошибка в потере/цикле, а не в графовой сети.
E1: графовая сеть на чистых событиях, но потеря MSE ||p − n||² вместо угла.
"""
import sys
import numpy as np
import torch
from torch_geometric.loader import DataLoader

sys.path.insert(0, "/home/levos/experiments/2026-10-13_direction_k4")
from train_direction import (DirDataset, DirLoopedMPNN, angle_rad, fixed_val_set,  # noqa: E402
                             run_batch, with_k_edges, STATS_PATH)

import os
torch.set_num_threads(4)
torch.manual_seed(0)
mode = sys.argv[1]
STD = torch.tensor([1385.5889, 40.128475, 39.014675, 154.53514])
st = torch.load(STATS_PATH, weights_only=True)
dev = torch.device(os.environ.get("DIAG_DEV", "cpu"))
STEPS = int(os.environ.get("DIAG_STEPS", "3000"))
EVERY = int(os.environ.get("DIAG_EVERY", "500"))


def clean(d):
    keep = d.y == 1
    if keep.sum() < 2:
        return None
    d = d.clone()
    d.x, d.y, d.lab = d.x[keep], d.y[keep], d.lab[keep]
    return with_k_edges(d)


def cov_feature(d):
    t = d.x[:, 1] * STD[0]
    r = d.x[:, 2:5] * STD[1:]
    v = ((t - t.mean())[:, None] * (r - r.mean(0))).sum(0)
    return v / (v.norm() + 1e-9)


val = [c for c in (clean(d) for d in fixed_val_set(4800)) if c is not None]
if mode == "E0":
    Xv = torch.stack([cov_feature(d) for d in val]).double()
    Nv = torch.cat([d.n for d in val])
    print(f"E0: формула сама по себе (вектор ковариации как предсказание): медиана "
          f"{torch.rad2deg(angle_rad(Xv, Nv)).median():.2f}°", flush=True)
    model = torch.nn.Sequential(torch.nn.Linear(3, 64), torch.nn.GELU(), torch.nn.Linear(64, 3)).double()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    stream, step = iter(DirDataset("train")), 0
    while step < STEPS:
        batch = []
        while len(batch) < 48:
            c = clean(next(stream))
            if c is not None:
                batch.append(c)
        X = torch.stack([cov_feature(d) for d in batch]).double()
        N = torch.cat([d.n for d in batch])
        loss = angle_rad(model(X), N).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        step += 1
        if step % EVERY == 0:
            with torch.no_grad():
                print(f"  шаг {step}: медиана MLP на val {torch.rad2deg(angle_rad(model(Xv), Nv)).median():.2f}°", flush=True)
elif mode in ("E2", "E3", "E2c"):
    if mode == "E2c":
        # гипотеза: тяжёлые хвосты входов (заряд до 252, ещё признак до 95) давят геометрию
        # в энкодере. Обрезаем все 21 признак до ±5 — больше ничего не меняем.
        import train_direction as TD
        _orig = TD.add_features_21_norm

        def _clipped(b, m, s):
            b = _orig(b, m, s)
            b.x = b.x.clamp(-5, 5)
            return b
        TD.add_features_21_norm = _clipped
    # положительный контроль: таргет — сам вектор ковариации, детерминированная функция входов.
    # E2 — съём с мастер-вершины (как в прогоне), E3 — среднее по хитам вместо мастера.
    from torch_geometric.utils import scatter
    from train_direction import add_features_21_norm, append_master_vertex  # noqa
    from train_loop import geom_edge_attr_full, get_fc_edge_index_with_master  # noqa

    class MeanPool(DirLoopedMPNN):
        def forward(self, x_full, edge_index, num_real, batch_hits):
            outs, h = [], None
            tzxy = x_full[:, 1:5].contiguous()
            ea = geom_edge_attr_full(tzxy, edge_index)
            ei_fc = get_fc_edge_index_with_master(batch_hits, num_real)
            ea_fc = geom_edge_attr_full(tzxy, ei_fc)
            h = self.enc(x_full)
            for _ in range(self.loops):
                h = self._one_pass(h, edge_index, ea, ei_fc, ea_fc)
                outs.append(self.head(scatter(h[:num_real], batch_hits, dim=0, reduce="mean")))
            return outs

    model = (MeanPool(2, 3) if mode == "E3" else DirLoopedMPNN(2, 3)).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for d in val:
        d.c = cov_feature(d).double()[None]
    loader = DataLoader(val, batch_size=96)

    def med():
        model.eval()
        with torch.no_grad():
            e = torch.cat([torch.rad2deg(angle_rad(run_batch(model, b, dev, st["means"].to(dev), st["stds"].to(dev))[1][-1],
                                                   b.c.to(dev))).cpu() for b in loader])
        model.train()
        return e.median().item()

    stream, step, buf = iter(DirDataset("train")), 0, []
    print(f"{mode}: до обучения {med():.2f}°", flush=True)
    while step < STEPS:
        c = clean(next(stream))
        if c is None:
            continue
        c.c = cov_feature(c).double()[None]
        buf.append(c)
        if len(buf) < 48:
            continue
        b = next(iter(DataLoader(buf, batch_size=48)))
        buf = []
        bb, outs = run_batch(model, b, dev, st["means"].to(dev), st["stds"].to(dev))
        loss = torch.stack([angle_rad(o, bb.c).mean() + 0.1 * ((o.norm(dim=1) - 1) ** 2).mean()
                            for o in outs]).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        step += 1
        if step % EVERY == 0:
            print(f"  шаг {step}: ошибка до вектора ковариации, медиана {med():.2f}°", flush=True)
else:
    model = DirLoopedMPNN(2, 3)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loader = DataLoader(val, batch_size=96)

    def med():
        model.eval()
        with torch.no_grad():
            e = torch.cat([torch.rad2deg(angle_rad(run_batch(model, b, dev, st["means"], st["stds"])[1][-1],
                                                   b.n)) for b in loader])
        model.train()
        return e.median().item()

    stream, step, buf = iter(DirDataset("train")), 0, []
    print(f"E1 (MSE): до обучения {med():.2f}°", flush=True)
    while step < STEPS:
        c = clean(next(stream))
        if c is None:
            continue
        buf.append(c)
        if len(buf) < 48:
            continue
        b = next(iter(DataLoader(buf, batch_size=48)))
        buf = []
        bb, outs = run_batch(model, b, dev, st["means"], st["stds"])
        loss = torch.stack([((o.double() - bb.n) ** 2).sum(1).mean() for o in outs]).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        step += 1
        if step % EVERY == 0:
            print(f"  шаг {step}: медиана на val {med():.2f}°", flush=True)
