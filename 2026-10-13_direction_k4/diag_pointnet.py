"""«Мешок точек» на чистых событиях (13.10): хит = (t − t̄, r − r̄) в физических единицах,
φ — MLP на хит, среднее по хитам, ρ — MLP → вектор. Таргет 'cov' — вектор ковариации
(положительный контроль, функция входов), 'n' — истинное направление.
"""
import sys
import torch
from torch_geometric.utils import scatter
from torch_geometric.loader import DataLoader

sys.path.insert(0, "/home/levos/experiments/2026-10-13_direction_k4")
from train_direction import DirDataset, angle_rad, fixed_val_set  # noqa: E402

torch.set_num_threads(4)
torch.manual_seed(0)
target = sys.argv[1]
STD = torch.tensor([1385.5889, 40.128475, 39.014675, 154.53514])
SCALE = torch.tensor([100.0, 30.0, 30.0, 30.0])     # нс и метры → порядок единицы


def clean(d):
    keep = d.y == 1
    if keep.sum() < 2:
        return None
    d = d.clone()
    tr = d.x[keep, 1:5] * STD
    t, r = tr[:, 0], tr[:, 1:]
    v = ((t - t.mean())[:, None] * (r - r.mean(0))).sum(0)
    d.c = (v / (v.norm() + 1e-9)).double()[None]
    d.f = (tr - tr.mean(0)) / SCALE                 # центрированные по событию t, x, y, z
    d.x = d.x[keep]
    d.y = d.y[keep]
    d.lab = d.lab[keep]
    return d


phi = torch.nn.Sequential(torch.nn.Linear(4, 128), torch.nn.GELU(), torch.nn.Linear(128, 128), torch.nn.GELU())
rho = torch.nn.Sequential(torch.nn.Linear(128, 128), torch.nn.GELU(), torch.nn.Linear(128, 3))
params = list(phi.parameters()) + list(rho.parameters())
opt = torch.optim.Adam(params, lr=1e-3)


def fwd(b):
    return rho(scatter(phi(b.f), b.batch, dim=0, reduce="mean"))


val = [c for c in (clean(d) for d in fixed_val_set(4800)) if c is not None]
loader = DataLoader(val, batch_size=256)


def med():
    with torch.no_grad():
        return torch.cat([torch.rad2deg(angle_rad(fwd(b), b.c if target == "cov" else b.n)) for b in loader]).median().item()


print(f"таргет {target}: до обучения {med():.2f}°", flush=True)
stream, step, buf = iter(DirDataset("train")), 0, []
while step < 4000:
    c = clean(next(stream))
    if c is None:
        continue
    buf.append(c)
    if len(buf) < 48:
        continue
    b = next(iter(DataLoader(buf, batch_size=48)))
    buf = []
    o = fwd(b)
    loss = angle_rad(o, b.c if target == "cov" else b.n).mean() + 0.1 * ((o.norm(dim=1) - 1) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    step += 1
    if step % 500 == 0:
        print(f"  шаг {step}: медиана {med():.2f}°", flush=True)
