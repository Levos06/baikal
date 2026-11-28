"""Графовая сеть + четыре признака «смещение хита от центра события» (t, x, y, z, в нс/100 и
м/30, одинаково по осям) — ровно то, что видел «мешок точек», который учит задачу сразу.
Больше ничего не меняется: та же петля L2×N3 + полносвязный, мастер-вершина, угловая потеря
со штрафом за длину выхода. Чистые события. Таргет: 'cov' или 'n'.
"""
import os
import sys
import torch
from torch_geometric.loader import DataLoader
from torch_geometric.utils import scatter

sys.path.insert(0, "/home/levos/experiments/2026-10-13_direction_k4")
import train_direction as TD  # noqa: E402
from train_direction import DirDataset, DirLoopedMPNN, angle_rad, fixed_val_set, with_k_edges, STATS_PATH  # noqa
from train_loop import LoopedMPNN  # noqa: E402

torch.set_num_threads(4)
torch.manual_seed(0)
target = sys.argv[1]
STD = torch.tensor([1385.5889, 40.128475, 39.014675, 154.53514])
SCALE = torch.tensor([100.0, 30.0, 30.0, 30.0])
dev = torch.device(os.environ.get("DIAG_DEV", "cpu"))
_orig = TD.add_features_21_norm


def add_centered(b, m, s):
    b = _orig(b, m, s)
    tr = b.x[:, 1:5] * STD.to(b.x.device)
    centre = scatter(tr, b.batch, dim=0, reduce="mean")[b.batch]
    b.x = torch.cat([b.x, (tr - centre) / SCALE.to(b.x.device)], dim=1)
    return b


TD.add_features_21_norm = add_centered


class Dir25(DirLoopedMPNN):
    def __init__(self):
        LoopedMPNN.__init__(self, 25, 3, layers=2, loops=3, feedback="none", fc="last")


def clean(d):
    keep = d.y == 1
    if keep.sum() < 2:
        return None
    d = d.clone()
    tr = d.x[keep, 1:5] * STD
    t, r = tr[:, 0], tr[:, 1:]
    v = ((t - t.mean())[:, None] * (r - r.mean(0))).sum(0)
    d.c = (v / (v.norm() + 1e-9)).double()[None]
    d.x, d.y, d.lab = d.x[keep], d.y[keep], d.lab[keep]
    return with_k_edges(d)


st = torch.load(STATS_PATH, weights_only=True)
means, stds = st["means"].to(dev), st["stds"].to(dev)
model = Dir25().to(dev)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
val = [c for c in (clean(d) for d in fixed_val_set(4800)) if c is not None]
loader = DataLoader(val, batch_size=96)


def tgt(b):
    return b.c if target == "cov" else b.n


def med():
    model.eval()
    with torch.no_grad():
        e = torch.cat([torch.rad2deg(angle_rad(TD.run_batch(model, b, dev, means, stds)[1][-1], tgt(b).to(dev))).cpu()
                       for b in loader])
    model.train()
    return e.median().item()


print(f"таргет {target}: до обучения {med():.2f}°", flush=True)
stream, step, buf = iter(DirDataset("train")), 0, []
while step < 3000:
    c = clean(next(stream))
    if c is None:
        continue
    buf.append(c)
    if len(buf) < 48:
        continue
    b = next(iter(DataLoader(buf, batch_size=48)))
    buf = []
    bb, outs = TD.run_batch(model, b, dev, means, stds)
    loss = torch.stack([angle_rad(o, tgt(bb)).mean() + 0.1 * ((o.norm(dim=1) - 1) ** 2).mean() for o in outs]).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    step += 1
    if step % 500 == 0:
        print(f"  шаг {step}: медиана {med():.2f}°", flush=True)
