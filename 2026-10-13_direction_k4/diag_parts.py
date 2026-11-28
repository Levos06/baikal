"""Сужение поиска (13.10). Графовая сеть не учит направление даже при центрированных
признаках во входе, а «мешок точек» на тех же четырёх признаках учит сразу.
  G2: «мешок точек» на всех 25 признаках (21 стандартный + 4 центрированных) — портят ли
      стандартные признаки обучение сами по себе;
  G1: энкодер графовой сети (Linear + LayerNorm + GELU) → среднее по хитам → голова графовой
      сети, без слоёв сообщений — не в энкодере ли дело.
Чистые события, таргет — истинное направление n.
"""
import sys
import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader
from torch_geometric.utils import scatter

sys.path.insert(0, "/home/levos/experiments/2026-10-13_direction_k4")
import train_direction as TD  # noqa: E402
from train_direction import DirDataset, angle_rad, fixed_val_set, with_k_edges, STATS_PATH  # noqa

torch.set_num_threads(4)
torch.manual_seed(0)
mode = sys.argv[1]
STD = torch.tensor([1385.5889, 40.128475, 39.014675, 154.53514])
SCALE = torch.tensor([100.0, 30.0, 30.0, 30.0])
st = torch.load(STATS_PATH, weights_only=True)


def feats(b):
    b = TD.add_features_21_norm(b, st["means"], st["stds"])
    tr = b.x[:, 1:5] * STD
    centre = scatter(tr, b.batch, dim=0, reduce="mean")[b.batch]
    return torch.cat([b.x, (tr - centre) / SCALE], dim=1)


def clean(d):
    keep = d.y == 1
    if keep.sum() < 2:
        return None
    d = d.clone()
    d.x, d.y, d.lab = d.x[keep], d.y[keep], d.lab[keep]
    return with_k_edges(d)


if mode in ("S1", "S2", "S3") or mode[0] in "DM":
    # один слой сообщений поверх того же энкодера: S1 — временной граф, S2 — полный граф,
    # S3 — полный граф, но без последнего LayerNorm в функции обновления
    from train_loop import (LoopedMPNN, append_master_vertex, geom_edge_attr_full,
                            get_fc_edge_index_with_master)
    # D<слои>x<проходы>: та же сеть, что в прогоне (полносвязный последним в ядре), разная глубина
    # D<L>x<N> — съём средним по хитам, M<L>x<N> — с мастер-вершины (как в рабочем скрипте)
    L, N = (int(v) for v in mode[1:].split("x")) if mode[0] in "DM" else (1, 1)
    net = LoopedMPNN(25, 3, layers=L, loops=N, fc="none" if mode == "S1" else "last")
    if mode == "S3":
        net.core[0].u = nn.Sequential(*list(net.core[0].u.children())[:-1])
    enc, head = net.enc, net.head

    def fwd(b):
        x = feats(b)
        b2 = b.clone(); b2.x = x
        x_f, ei, bh, nr = append_master_vertex(b2)
        tzxy = x_f[:, 1:5].contiguous()
        ea = geom_edge_attr_full(tzxy, ei)
        eif = get_fc_edge_index_with_master(bh, nr); eaf = geom_edge_attr_full(tzxy, eif)
        h = net.enc(x_f)
        for _ in range(net.loops):
            h = net._one_pass(h, ei, ea, eif, eaf)
        if mode[0] == "M":
            return net.head(h[nr:])
        return net.head(scatter(h[:nr], bh, dim=0, reduce="mean"))
    params = list(net.parameters())
elif mode == "G2":
    enc = nn.Sequential(nn.Linear(25, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU())
    head = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 3))
else:   # G1: ровно энкодер и голова графовой сети
    enc = nn.Sequential(nn.Linear(25, 256), nn.LayerNorm(256), nn.GELU())
    head = nn.Sequential(nn.Linear(256, 512), nn.GELU(), nn.Linear(512, 256), nn.GELU(), nn.Linear(256, 3))
if mode in ("G1", "G2"):
    params = list(enc.parameters()) + list(head.parameters())

    def fwd(b):
        return head(scatter(enc(feats(b)), b.batch, dim=0, reduce="mean"))
opt = torch.optim.Adam(params, lr=1e-3)


val = [c for c in (clean(d) for d in fixed_val_set(4800)) if c is not None]
loader = DataLoader(val, batch_size=256)


def med():
    with torch.no_grad():
        return torch.cat([torch.rad2deg(angle_rad(fwd(b), b.n)) for b in loader]).median().item()


print(f"{mode}: до обучения {med():.2f}°", flush=True)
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
    loss = angle_rad(o, b.n).mean() + 0.1 * ((o.norm(dim=1) - 1) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    step += 1
    if step % 500 == 0:
        print(f"  шаг {step}: медиана {med():.2f}°", flush=True)
