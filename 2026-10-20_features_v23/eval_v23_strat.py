"""Копия eval_v2_strat.py для признаков v2.3 (2026-10-20_features_v23). Оценка сетей v2.3 этого эксперимента на стратифицированном test (тот же набор и та же метрика, что у v1 —
2026-10-13_stratified_reeval): предсказания → preds/<тег>.npz, затем P@R0.95 по ШАЛ / nuatm / nue2 рядом с v1.
Чекпоинт — эпоха 1800, как у v1. Порядок хитов и разметка сверяются с _meta.npz предсказаний v1.
Запуск: python3 eval_v2_strat.py ТЕГ [ТЕГ ...]
"""
import glob
import os
import re
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

HERE = "/home/levos/experiments/2026-10-20_features_v23"
sys.path.insert(0, HERE)
sys.path.insert(0, "/home/levos/experiments/2026-10-13_stratified_reeval")
import train_sn_v23 as T  # noqa: E402
from analyze_strat import Curve, TYPES, PRED as PRED_V1  # noqa: E402  (метрика — та же функция, что у v1)

DATA = "/home/levos/experiments/data_test_strat/test"
OUT = f"{HERE}/preds"
EPOCH = 1800
V1 = {"база L2×N3+FC": ["fclast_L2_N3", "fclast_L2_N3_seed1", "fclast_L2_N3_seed2"],
      "последовательная L6+FC": ["seq_L6_fc2", "seq_L6_fc2_seed1", "seq_L6_fc2_seed2"],
      "петля L2×N3 без FC": ["loop_L2_N3", "loop_L2_N3_seed1", "loop_L2_N3_seed2"],
      "последовательная L6 без FC": ["ctrlB_L6_N1", "ctrlB_L6_N1_seed1", "ctrlB_L6_N1_seed2"],
      "L3×N3+FC": ["fclast_L3_N3", "fclast_L3_N3_seed1", "fclast_L3_N3_seed2"]}


def k_edges(e, k=4):
    n = e.x.size(0); i = np.arange(n)
    m = (np.abs(i[:, None] - i) <= k) & (i[:, None] != i)
    e.edge_index = torch.from_numpy(np.array(np.where(m))).long()
    return e


def predict(tag, dev):
    hdr = open(f"{HERE}/train_{tag}.log", encoding="utf-8").readline()
    g = lambda k, d="": (re.search(rf"{k}=(\S+)", hdr) or [None, d])[1]  # noqa: E731
    m = T.LoopedMPNN(T.IN_DIM, 2, layers=int(g("layers")), loops=int(g("loops")), fc=g("fc", "none"),
                     fc_period=int(g("fc_period", "0"))).to(dev)
    m.load_state_dict(torch.load(f"{HERE}/checkpoints/{tag}_{EPOCH}.pt", map_location=dev)); m.eval()
    ev = []
    for p in sorted(glob.glob(f"{DATA}/*.pt")):
        ev.extend(torch.load(p, weights_only=False))
    probs, ys = [], []
    with torch.no_grad():
        for b in DataLoader([k_edges(e) for e in ev], batch_size=32, shuffle=False):
            b = T.featurize(b.to(dev))
            x_f, ei, bh, nr = T.append_master_vertex(b)
            probs.append(F.softmax(m(x_f, ei, nr, return_all=True, batch_hits=bh)[-1], 1)[:, 1].cpu().numpy())
            ys.append(b.y.cpu().numpy())
    meta = np.load(f"{PRED_V1}/_meta.npz")
    assert np.array_equal(np.concatenate(ys).astype(np.int8), meta["y"]), "порядок хитов не совпал с v1"
    os.makedirs(OUT, exist_ok=True)
    np.savez(f"{OUT}/{tag}.npz", p=np.concatenate(probs))


if __name__ == "__main__":
    dev = torch.device(os.environ.get("EVAL_DEV", "cpu"))
    torch.set_num_threads(10)
    for tag in sys.argv[1:]:
        if not os.path.exists(f"{OUT}/{tag}.npz"):
            predict(tag, dev)
    meta = np.load(f"{PRED_V1}/_meta.npz"); y, typ, ev = meta["y"], meta["typ"], meta["ev"]
    def row(path):
        p = np.load(path)["p"]
        return [Curve(p[typ == k], y[typ == k], np.ones((typ == k).sum()), ev[typ == k]).p_at_r() for k in TYPES]
    print("P@R0.95 на стратифицированном test, эпоха 1800:", " / ".join(TYPES.values()))
    for name, tags in V1.items():
        have = [t for t in tags if os.path.exists(f"{PRED_V1}/{t}.npz")]
        if have:
            R = np.array([row(f"{PRED_V1}/{t}.npz") for t in have])
            print(f"  v1 {name:28s} " + "  ".join(f"{R[:, i].min():.4f}–{R[:, i].max():.4f}" for i in range(3)) + f"  ({len(have)} зерна)")
    for tag in sys.argv[1:]:
        print(f"  v2.3 {tag:26s} " + "  ".join(f"{v:.4f}" for v in row(f"{OUT}/{tag}.npz")))
