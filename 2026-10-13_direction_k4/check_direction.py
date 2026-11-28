"""Проверки до первого прогона направления. Каждая должна уметь провалиться."""
import sys
import numpy as np
import torch
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader

sys.path.insert(0, "/home/levos/experiments/2026-10-13_direction_k4")
from train_direction import (DirDataset, DirLoopedMPNN, angle_rad, fixed_val_set,  # noqa: E402
                             run_batch, with_k_edges, STATS_PATH)

import os
dev = torch.device(os.environ.get("CHECK_DEV", "cuda:0"))
# на чужой или занятой карте проверка должна падать сама, а не теснить соседа
torch.cuda.set_per_process_memory_fraction(float(os.environ.get("MEMFRAC", "1.0")), dev)
torch.manual_seed(0)
stats = torch.load(STATS_PATH, weights_only=True)
means, stds = stats["means"].to(dev), stats["stds"].to(dev)

# 1. угол: atan2-формула против арккосинуса скалярного произведения
a = torch.randn(100000, 3, dtype=torch.float64); a /= a.norm(dim=1, keepdim=True)
b = torch.randn(100000, 3, dtype=torch.float64); b /= b.norm(dim=1, keepdim=True)
ref = torch.arccos((a * b).sum(1).clamp(-1, 1))
print(f"[угол] atan2 против arccos, макс расхождение: {(angle_rad(a, b) - ref).abs().max():.2e} рад")
for eps in [1e-3, 1e-6, 1e-9, 0.0]:
    p = (b + eps * torch.randn_like(b)).requires_grad_(True)
    angle_rad(p, b).mean().backward()
    print(f"[угол] предсказание в {eps:g} от истины: градиент конечен = {bool(torch.isfinite(p.grad).all())}")
u = torch.tensor([[1.0, 0, 0]], dtype=torch.float64)
print(f"[угол] противоположные векторы: {torch.rad2deg(angle_rad(u, -u)).item():.4f}° (должно быть 180)")
print(f"[угол] ненормированное предсказание 5·n против n: {angle_rad(5 * u, u).item():.2e} (должно быть 0)")

# 2. рёбра: with_k_edges против того, что выдаёт загрузчик
it = iter(DirDataset("val"))
d_loader = next(it)
d_mine = with_k_edges(d_loader.clone())
print(f"[рёбра] with_k_edges совпадает с загрузчиком: {torch.equal(d_loader.edge_index, d_mine.edge_index)}"
      f" (рёбер {d_mine.edge_index.size(1)} на {d_mine.x.size(0)} хитов)")

# 3. порядок мастер-вершин и отсутствие перетекания между событиями
val = fixed_val_set(96, seed=1)
model = DirLoopedMPNN(2, 3).to(dev).eval()
ev = val[:8]
with torch.no_grad():
    _, together = run_batch(model, Batch.from_data_list(ev), dev, means, stds)
    alone = [run_batch(model, Batch.from_data_list([e]), dev, means, stds)[1][-1][0] for e in ev]
diff = [(alone[i] - together[-1][i]).abs().max().item() for i in range(8)]
shift = [(alone[i] - together[-1][i + 1]).abs().max().item() for i in range(7)]
print(f"[порядок] событие отдельно = его строка в батче: {sum(x < 1e-4 for x in diff)}/8, худшее {max(diff):.1e}")
print(f"[порядок] контроль: строка соседа совпала {sum(x < 1e-4 for x in shift)}/7 (должно быть 0)")

# 4. переобучение на 96 событиях: конвейер обязан уметь выучить хоть что-то
model = DirLoopedMPNN(2, 3, grad_ckpt=True).to(dev).train()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loader = DataLoader(val, batch_size=16, shuffle=True)
def med():
    model.eval()
    with torch.no_grad():
        e = [torch.rad2deg(angle_rad(run_batch(model, b, dev, means, stds)[1][-1],
                                     b.to(dev).n)).cpu() for b in DataLoader(val, batch_size=16)]
    model.train()
    return torch.cat(e).median().item()
start = med()
for step in range(134):          # 6 батчей по 16 → ~800 шагов
    for b in loader:
        bb, outs = run_batch(model, b, dev, means, stds)
        loss = torch.stack([angle_rad(o, bb.n).mean() for o in outs]).mean()
        opt.zero_grad(); loss.backward(); opt.step()
print(f"[переобучение] медиана на 96 событиях: до {start:.1f}°, после 800 шагов {med():.2f}°")
