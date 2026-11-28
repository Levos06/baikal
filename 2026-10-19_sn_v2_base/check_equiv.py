"""Отдельный скрипт train_sn_v2.py обязан считать ровно то же, что train_loop.py --feat v2 (на нём шли первые
полтора часа зёрен 19.10): одна инициализация, один батч → побитно одинаковый выход и потеря, для базы и для
последовательной."""
import importlib.util, glob, sys
import torch, torch.nn.functional as F
from torch_geometric.loader import DataLoader


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m


A = load("flag", "/home/levos/experiments/2026-09-22_mpnn_loop_k4/train_loop.py"); A.set_feat("v2")
B = load("solo", "/home/levos/experiments/2026-10-19_sn_v2_base/train_sn_v2.py")
ev = torch.load(sorted(glob.glob("/home/levos/experiments/data_processed_50k/val/*.pt"))[0], weights_only=False)[:32]
sys.path.insert(0, "/home/levos/experiments/2026-10-13_direction_k4")
for e in ev:
    n = e.x.size(0); i = torch.arange(n)
    m = ((i[:, None] - i).abs() <= 4) & (i[:, None] != i); e.edge_index = torch.stack(torch.where(m))
b = next(iter(DataLoader(ev, batch_size=32)))
for kw in (dict(layers=2, loops=3, fc="last"), dict(layers=6, loops=1, fc_period=2)):
    torch.manual_seed(0); ma = A.LoopedMPNN(A.in_dim(), 2, **kw)
    torch.manual_seed(0); mb = B.LoopedMPNN(B.IN_DIM, 2, **kw)
    ba = A.featurize(b.clone(), None, None); bb = B.featurize(b.clone())
    xa, ea, ha, na = A.append_master_vertex(ba); xb, eb, hb, nb = B.append_master_vertex(bb)
    oa = ma(xa, ea, na, return_all=True, batch_hits=ha); ob = mb(xb, eb, nb, return_all=True, batch_hits=hb)
    la = torch.stack([F.cross_entropy(o, ba.y) for o in oa]).mean(); lb = torch.stack([F.cross_entropy(o, bb.y) for o in ob]).mean()
    d = max((x - y).abs().max().item() for x, y in zip(oa, ob))
    print(kw, f"признаки: {(ba.x - bb.x).abs().max().item():.1e}, выходы: {d:.1e}, потеря {la.item():.6f} / {lb.item():.6f}")
