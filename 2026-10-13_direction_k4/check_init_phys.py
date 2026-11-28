"""PLAN §15, сб п.2: старт с сети сигнал/шум + физические рёбра. На эпохе 0 сеть с физическими рёбрами обязана
считать ровно то же, что без них (нулевые столбцы под физические признаки). Проверка на CPU, val, eval-режим."""
import re
import sys
import torch
from torch_geometric.loader import DataLoader
sys.argv = [sys.argv[0]]
from train_direction import DirLoopedMPNN, init_state, load_signal_noise, run_batch, fixed_val_set, STATS_PATH

torch.set_default_dtype(torch.float64)   # в float64 нулевые столбцы обязаны давать совпадение до округления
st = torch.load(STATS_PATH, weights_only=True)
means, stds = st["means"].double(), st["stds"].double()
batches = list(DataLoader(fixed_val_set(96), batch_size=32, shuffle=False))
for b in batches:
    b.x = b.x.double()
for tag in ["fclast_L2_N3", "seq_L6_fc2"]:
    hdr = open(f"/home/levos/experiments/2026-09-22_mpnn_loop_k4/train_{tag}.log", encoding="utf-8").readline()
    g = lambda k, d="": (re.search(rf"{k}=(\S+)", hdr) or [None, d])[1]  # noqa: E731
    kw = dict(layers=int(g("layers")), loops=int(g("loops")), fc=g("fc", "none"), fc_period=int(g("fc_period", "0")),
              in_ch=25, aux_hit=True, nll=True)
    sn = {k: v.double() for k, v in load_signal_noise(tag, "cpu").state_dict().items()}
    A = DirLoopedMPNN(**kw)
    sa = init_state(A, sn); A.load_state_dict(sa)
    B = DirLoopedMPNN(**kw, phys_edges=True)
    sb = init_state(B, sn)
    padded = [k for k in sb if k in sn and sb[k].shape != sn[k].shape]
    for k in sb:                      # то, что не из сети сигнал/шум (голова направления), — общее у A и B
        if (k not in sn or k.startswith("head.")) and not k.startswith("hit_") and sa.get(k) is not None and sa[k].shape == sb[k].shape:
            sb[k] = sa[k].clone()
    B.load_state_dict(sb)
    A.eval(); B.eval(); dmax = 0.0
    with torch.no_grad():
        for b in batches:
            _, ra = run_batch(A, b.clone(), "cpu", means, stds, centered=True)
            _, rb = run_batch(B, b.clone(), "cpu", means, stds, centered=True)
            for x, y in zip(ra[0] + ra[1], rb[0] + rb[1]):
                dmax = max(dmax, (x - y).abs().max().item())
    print(f"{tag}: дополнено нулями {len(padded)} матриц ({', '.join(padded[:3])}...), "
          f"макс. расхождение выходов {dmax:.2e} -> {'OK' if dmax < 1e-9 else 'НЕ СОВПАДАЕТ'}")
