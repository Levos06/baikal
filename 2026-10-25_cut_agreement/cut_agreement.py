"""Насколько кат 8:2 «по сети» совпадает с катом «по истине».

Повод. Иван Вячеславович 25.10 спросил: «хочешь сказать, с катом 8-2 ПО ИСТИНЕ сеть не учится определять
направление?» Обучали мы с катом по предсказаниям сети сигнал/шум — как он сам просил 23.10 («кат — по
предсказаниям сети, не по разметке»), а отчётные числа считаем по истинной разметке (METHOD.md §2).
Вопрос, который надо закрыть числом: это вообще разные выборки событий или практически одна и та же?

Что считается. На тех же 16 000 событиях val, что и в `analyze_bins.py` (тот же отбор, те же зёрна):
- кат по истине: больше 8 истинных сигнальных хитов на не менее чем 2 гирляндах;
- кат по сети: больше 8 хитов с p > 0.5 у сети сигнал/шум на не менее чем 2 гирляндах (это `cut_batch`
  из train_dir_cut.py — тот самый код, которым накладывался кат при обучении).
Гирлянда опознаётся по паре (x, y), как везде в проекте.

Запуск: PYTHONPATH=/home/levos/experiments/2026-10-23_cut_training python3 cut_agreement.py [N]
"""
import glob
import os
import sys

import numpy as np
import torch
from torch_geometric.loader import DataLoader

N_EV = int(sys.argv[1]) if len(sys.argv) > 1 else 16000
sys.argv = sys.argv[:1]
sys.path.insert(0, "/home/levos/experiments/2026-10-23_cut_training")
from train_dir_cut import (DATA_DIR, STATS_PATH, cut_batch, load_signal_noise,  # noqa: E402
                           with_k_edges)

dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
st = torch.load(STATS_PATH, weights_only=True)
means, stds = st["means"].to(dev), st["stds"].to(dev)

events = []
for p in sorted(glob.glob(os.path.join(DATA_DIR, "val", "*.pt"))):
    events.extend(torch.load(p, weights_only=False))
fixed = set(np.random.default_rng(0).choice(len(events), size=4800, replace=False).tolist())
rest = np.array([i for i in range(len(events)) if i not in fixed])
pick = np.sort(np.random.default_rng(21).choice(rest, size=N_EV, replace=False))
ev = [with_k_edges(events[i]) for i in pick]
for k, d in enumerate(ev):
    d.idx = torch.tensor([k])

# --- кат по истине, ровно как в analyze_bins.py
nsig = np.array([int((d.y == 1).sum()) for d in ev])
nstr = np.array([len({(round(a / 0.03), round(c / 0.03))
                      for a, c in d.x[d.y == 1][:, 2:4].tolist()}) for d in ev])
cut_true = (nsig > 8) & (nstr >= 2)

# --- кат по сети, ровно тем же кодом, что при обучении
fm = load_signal_noise("fclast_L2_N3", dev)
cut_net = np.zeros(N_EV, dtype=bool)
for b in DataLoader(ev, batch_size=32, shuffle=False):
    cb, _ = cut_batch(fm, b, dev, means, stds)
    if cb is not None:
        cut_net[cb.idx.cpu().numpy()] = True

a, b_ = cut_true, cut_net
both, only_t, only_n, neither = (a & b_).sum(), (a & ~b_).sum(), (~a & b_).sum(), (~a & ~b_).sum()
print(f"событий {N_EV}")
print(f"кат по истине: {a.mean():.1%} ({a.sum()}),  кат по сети: {b_.mean():.1%} ({b_.sum()})")
print(f"совпадают на {(a == b_).mean():.1%} событий")
print(f"  в обоих катах            {both}")
print(f"  только по истине         {only_t}")
print(f"  только по сети           {only_n}")
print(f"  ни в одном               {neither}")
if both:
    print(f"полнота ката по сети относительно истины: {both / max(a.sum(), 1):.1%}; "
          f"точность: {both / max(b_.sum(), 1):.1%}")
np.savez(f"cut_agreement_{N_EV}.npz", cut_true=cut_true, cut_net=cut_net, nsig=nsig, nstr=nstr)
