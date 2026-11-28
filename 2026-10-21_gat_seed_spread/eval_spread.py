"""Вторые зёрна GATv2 + полносвязный k=4 на стратифицированном test, эпоха 700 — рядом с первыми зёрнами.

Метрика и набор — те же, что у главы петель (2026-10-13_stratified_reeval): P@R0.95 по хитам событий типа,
порядок хитов сверяется с _meta.npz предсказаний v1. Первые зёрна берутся из уже посчитанных предсказаний
2026-10-20_features_v23 (preds_v1_эпоха700.npz, preds_v2.3_эпоха700.npz), вторые считаются здесь.
Критерий — в NOTES.md: пересечение диапазонов двух зёрен на nuatm = остаток разрыва шум.
Запуск: CUDA_VISIBLE_DEVICES=<uuid> python3 eval_spread.py
"""
import glob
import importlib.util
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

sys.path.insert(0, "/home/levos/experiments/2026-10-13_stratified_reeval")
from analyze_strat import Curve, TYPES, PRED as PRED_V1  # noqa: E402

HERE = "/home/levos/experiments/2026-10-21_gat_seed_spread"
V23 = "/home/levos/experiments/2026-10-20_features_v23"   # первые зёрна: предсказания уже посчитаны
torch.set_num_threads(10)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m


V1 = load("gat_v1", f"{HERE}/train_gat_v1.py")
V2 = load("gat_v23", f"{HERE}/train_gat_v23.py")

ev = []
for p in sorted(glob.glob("/home/levos/experiments/data_test_strat/test/*.pt")):
    ev.extend(torch.load(p, weights_only=False))
for e in ev:
    n = e.x.size(0); i = np.arange(n)
    m = (np.abs(i[:, None] - i) <= 4) & (i[:, None] != i)
    e.edge_index = torch.from_numpy(np.array(np.where(m))).long()
meta = np.load(f"{PRED_V1}/_meta.npz"); y, typ, evi = meta["y"], meta["typ"], meta["ev"]


def show(name, path):
    p = np.load(path)["p"]
    r = [Curve(p[typ == k], y[typ == k], np.ones((typ == k).sum()), evi[typ == k]).p_at_r() for k in TYPES]
    print(f"  {name:18s} " + "  ".join(f"{v:.4f}" for v in r), flush=True)


def run(mod, feat, in_ch, ckpt, name):
    path = f"{HERE}/preds_{name}.npz"
    if not os.path.exists(path):
        dev = mod.DEVICE
        m = mod.GATv2_FCLast(in_ch, 2).to(dev); m.load_state_dict(torch.load(ckpt, map_location=dev)); m.eval()
        probs, ys = [], []
        with torch.no_grad():
            for b in DataLoader(ev, batch_size=32, shuffle=False):
                b = feat(b.to(dev))
                probs.append(F.softmax(m(b.x, b.edge_index, b.batch), 1)[:, 1].cpu().numpy()); ys.append(b.y.cpu().numpy())
        assert np.array_equal(np.concatenate(ys).astype(np.int8), y), "порядок хитов не совпал"
        np.savez(path, p=np.concatenate(probs))
    show(name, path)


print("P@R0.95, стратифицированный test, эпоха 700:", " / ".join(TYPES.values()), flush=True)
show("v1 зерно 0", f"{V23}/preds_v1_эпоха700.npz")
run(V1, V1.add_features_21_norm, 21, f"{HERE}/checkpoints/gat_v1_s1_700.pt", "v1 зерно 1")
show("v2.3 зерно 0", f"{V23}/preds_v2.3_эпоха700.npz")
run(V2, V2.add_features_v2, V2.F2.HIT_DIM, f"{HERE}/checkpoints/gat_v23_s1_700.pt", "v2.3 зерно 1")
