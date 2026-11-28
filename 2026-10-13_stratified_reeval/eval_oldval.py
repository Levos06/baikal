"""Проверка 3: тот же конвейер инференса на СТАРОМ val (первые 100 000 событий, ШАЛы), на котором
шла валидация во время обучения. Сравнение с логом обучения около эпохи 1800."""
import glob
import os
import re
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

sys.path.insert(0, "/home/levos/experiments/2026-10-13_stratified_reeval")
from eval_strat import build_model, LOOP  # noqa: E402
from train_loop import add_features_21_norm, append_master_vertex, STATS_PATH, calculate_metrics  # noqa
from train_direction import with_k_edges  # noqa: E402

dev = torch.device(os.environ.get("EVAL_DEV", "cuda:1"))
torch.cuda.set_per_process_memory_fraction(float(os.environ.get("MEMFRAC", "1.0")), dev)
st = torch.load(STATS_PATH, weights_only=True)
means, stds = st["means"].to(dev), st["stds"].to(dev)
events = []
for p in sorted(glob.glob("/home/levos/experiments/data_processed_50k/val/*.pt")):
    events.extend(torch.load(p, weights_only=False))
events = [with_k_edges(e) for e in events]
rng = np.random.default_rng(0)
for tag in ["fclast_L2_N3", "fclast_L2_N3_seed1", "fclast_L2_N3_seed2"]:
    m = build_model(tag, dev)
    P, Y, E = [], [], []
    base = 0
    with torch.no_grad():
        for b in DataLoader(events, batch_size=8, shuffle=False):
            b = add_features_21_norm(b.to(dev), means, stds)
            x_f, ei, bh, nr = append_master_vertex(b)
            o = m(x_f, ei, nr, return_all=True, batch_hits=bh)[-1]
            P.append(F.softmax(o, 1)[:, 1].cpu().numpy()); Y.append(b.y.cpu().numpy())
            E.append((base + b.batch).cpu().numpy()); base += b.num_graphs
    P, Y, E = np.concatenate(P), np.concatenate(Y), np.concatenate(E)
    full = calculate_metrics(Y, P)[2]
    subs = []
    for _ in range(200):
        pick = np.zeros(base, bool); pick[rng.choice(base, 2400, replace=False)] = True
        mk = pick[E]
        subs.append(calculate_metrics(Y[mk], P[mk])[2])
    logv = []
    for ln in open(f"{LOOP}/train_{tag}.log", encoding="utf-8"):
        q = ln.split("|")
        try:
            ep, v = int(q[0]), float(q[10])
        except (ValueError, IndexError):
            continue
        if 1700 <= ep <= 1900:
            logv.append(v)
    print(f"{tag}: старый val целиком {full:.4f} | по 2400 событий {np.mean(subs):.4f} ± {np.std(subs):.4f} | "
          f"лог обучения, эпохи 1700–1900: {np.mean(logv):.4f} ± {np.std(logv):.4f}", flush=True)
