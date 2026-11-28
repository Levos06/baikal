"""Статистики нормировки признаков v2.3 (копия build_stats_v2.py из 2026-10-18_features_v2) (хиты и рёбра) по смеси train сигнал/шум — все типы в доле train.
v1 считал их на старом val, то есть только на ШАЛах (`tools/calculate_21feat_stats.py`).
Запуск: python3 build_stats_v2.py N_EVENTS  → tools/feat_stats_v23.pt
"""
import glob
import random
import sys

import torch
from torch_geometric.loader import DataLoader

sys.path.insert(0, "/home/levos/experiments/2026-10-20_features_v23")
sys.path.insert(0, "/home/levos/experiments/2026-10-13_direction_k4")
from features_v23 import edge_attr_v2, fc_edge_index_no_self, hit_features_raw, phys, HIT_NAMES, EDGE_NAMES  # noqa
from train_direction import with_k_edges  # noqa

N = int(sys.argv[1])
torch.set_num_threads(10)
random.seed(0)
files = sorted(glob.glob("/home/levos/experiments/data_processed_50k/train/*.pt"))
ev = []
for f in random.sample(files, 4):
    d = torch.load(f, weights_only=False)
    ev.extend(random.sample(d, N // 4))
ev = [with_k_edges(e) for e in ev]
H, E_t, E_f, LQ = [], [], [], []
for b in DataLoader(ev, batch_size=128):
    H.append(hit_features_raw(b.x[:, :5], b.batch, b.edge_index))
    LQ.append(torch.log(phys(b.x[:, :5])[:, 0].clamp(min=1e-6)))   # та же граница, что в input5
    E_t.append(edge_attr_v2(b.x[:, :5], b.edge_index))
    nr = b.x.size(0)
    fc = fc_edge_index_no_self(b.batch, nr)[:, : -2 * nr]          # только хит-хит, без звезды мастера
    sel = torch.randperm(fc.size(1))[: 20 * nr]                      # подвыборка пар полного графа
    E_f.append(edge_attr_v2(b.x[:, :5], fc[:, sel]))
H, E_t, E_f, LQ = torch.cat(H), torch.cat(E_t), torch.cat(E_f), torch.cat(LQ)
E = torch.cat([E_t, E_f])            # рёбра обоих графов: одна нормировка на оба слоя
assert torch.isfinite(H).all() and torch.isfinite(E).all() and torch.isfinite(LQ).all(), "нечисловые значения"
st = {"logq_mean": LQ.mean(), "logq_std": LQ.std(), "hit_means": H.mean(0), "hit_stds": H.std(0), "edge_means": E.mean(0), "edge_stds": E.std(0),
      "hit_names": HIT_NAMES, "edge_names": EDGE_NAMES, "n_events": len(ev)}
torch.save(st, "/home/levos/experiments/tools/feat_stats_v23.pt")
print(f"событий {len(ev)}, хитов {len(H)}, рёбер {len(E)}; log q: mean {LQ.mean():.4f} std {LQ.std():.4f}")
for n, m, s in zip(HIT_NAMES, st["hit_means"], st["hit_stds"]):
    print(f"  хит  {n:16s} mean {m:10.4f}  std {s:10.4f}")
for n, m, s in zip(EDGE_NAMES, st["edge_means"], st["edge_stds"]):
    print(f"  ребро {n:15s} mean {m:10.4f}  std {s:10.4f}")
