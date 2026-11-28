"""Диагностика схлопывания в константу (13.10): та же сеть, но в событии оставлены только
сигнальные хиты (истинная разметка). Если так сеть учится быстро — конвейер исправен, а
мешает шум. Если и так стоит на константе — ищу ошибку в самом конвейере или шаг обучения мал.
Считается на процессоре: в чистом событии 4–11 хитов, графы крошечные.
"""
import sys
import time
import numpy as np
import torch
from torch_geometric.loader import DataLoader

sys.path.insert(0, "/home/levos/experiments/2026-10-13_direction_k4")
from train_direction import (DirDataset, DirLoopedMPNN, angle_rad, fixed_val_set,  # noqa: E402
                             run_batch, with_k_edges, STATS_PATH)

torch.set_num_threads(4)
torch.manual_seed(0)
lr = float(sys.argv[1])
steps = int(sys.argv[2])
# штраф за длину выхода: угловая потеря не зависит от |p|, её градиент ⟂ p, и каждый шаг
# удлиняет p — эффективный угловой шаг падает как 1/|p|². Штраф держит |p| около 1.
norm_pen = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
dev = torch.device("cpu")
st = torch.load(STATS_PATH, weights_only=True)
means, stds = st["means"], st["stds"]


def clean(d):
    keep = d.y == 1
    if keep.sum() < 2:
        return None
    d = d.clone()
    d.x, d.y, d.lab = d.x[keep], d.y[keep], d.lab[keep]
    return with_k_edges(d)


def clean_stream():
    for d in DirDataset("train"):
        c = clean(d)
        if c is not None:
            yield c


val = [c for c in (clean(d) for d in fixed_val_set(4800)) if c is not None]
val_loader = DataLoader(val, batch_size=96)


def med():
    model.eval()
    e = []
    with torch.no_grad():
        for b in val_loader:
            bb, outs = run_batch(model, b, dev, means, stds)
            e.append(torch.rad2deg(angle_rad(outs[-1], bb.n)))
    model.train()
    return torch.cat(e).median().item()


model = DirLoopedMPNN(2, 3)
opt = torch.optim.Adam(model.parameters(), lr=lr)
print(f"lr={lr} штраф={norm_pen}: val событий с ≥2 сигнальными хитами {len(val)}; до обучения медиана {med():.1f}°", flush=True)
buf, t0, step = [], time.time(), 0
for d in clean_stream():
    buf.append(d)
    if len(buf) < 48:
        continue
    b = next(iter(DataLoader(buf, batch_size=48)))
    buf = []
    bb, outs = run_batch(model, b, dev, means, stds)
    loss = torch.stack([angle_rad(o, bb.n).mean() for o in outs]).mean()
    loss = loss + norm_pen * torch.stack([((o.norm(dim=1) - 1) ** 2).mean() for o in outs]).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    step += 1
    if step % 500 == 0:
        print(f"  шаг {step}: медиана на val {med():.2f}°, |p| {outs[-1].norm(dim=1).median():.2f}  ({time.time() - t0:.0f} с)", flush=True)
    if step >= steps:
        break
