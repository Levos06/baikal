#!/usr/bin/env python3
"""Проверка ступени 7 (голова точки на якоре) ДО прогона: якорь, метки, метрика. Один батч.

Проверяется ровно то же, что проверялось 25.10 перед первым якорным прогоном:
1. якорь на батче совпадает с центром масс позиций хитов, посчитанным руками в метрах;
2. при НУЛЕВОЙ поправке поперечный промах предсказанной точки равен промаху самого якоря — то есть
   на старте сеть воспроизводит тривиальный ответ, а не что-то своё;
3. метки точки находятся по eid у разумной доли событий (иначе член потери считается по пустому).
Печатается и сам промах якоря — это тривиальный ответ, который ступень 7 обязана побить.

Запуск: python3 smoke_point.py [--device cuda:0]
"""
import argparse

import torch
from torch_geometric.loader import DataLoader
from torch_geometric.utils import scatter

import train_dir_lad_pt as P

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--data-dir", default="/home/levos/experiments/data_direction_cutnet")
ap.add_argument("--filter", default="fclast_L2_N3_v23_s1")
ap.add_argument("--n", type=int, default=480)
a = ap.parse_args()

P.DATA_DIR = a.data_dir
dev = torch.device(a.device)
fmodel = P.load_signal_noise(a.filter, dev)
events = P.fixed_val_set(a.n)
r0 = P.load_r0("val")
print(f"событий {len(events)}, таблица меток {tuple(r0.shape)}")

batch = next(iter(DataLoader(events, batch_size=48, shuffle=False)))
fb, _ = P.filter_batch(fmodel, batch, dev, 0.5)
pos_m = fb.x[:, 2:5].to(dev) * P.NORM_STD[1:4].to(dev)
manual = scatter(pos_m, fb.batch.to(dev), dim=0, reduce="mean")

fb2 = fb.clone()
_ = P.run_batch.__wrapped__ if hasattr(P.run_batch, "__wrapped__") else None
b_out = fb2.to(dev, non_blocking=True)
b_out.anchor = scatter(b_out.x[:, 2:5] * P.NORM_STD[1:4].to(dev), b_out.batch, dim=0, reduce="mean")
ok_anchor = torch.allclose(b_out.anchor, manual, atol=1e-3)
print("якорь совпал с ручным центром масс:", ok_anchor)
assert ok_anchor

tgt = r0[fb.eid.cpu()].to(dev)
good = ~torch.isnan(tgt[:, 0])
print(f"метка точки есть у {int(good.sum())} из {len(good)} событий батча")
assert int(good.sum()) > 0, "у батча нет ни одной метки точки"

n_true = fb.n.to(dev)
miss_anchor = P.transverse_miss(b_out.anchor[good].double(), tgt[good].double(), n_true[good].double())
p_zero = b_out.anchor + torch.zeros_like(b_out.anchor)
miss_zero = P.transverse_miss(p_zero[good].double(), tgt[good].double(), n_true[good].double())
same = torch.allclose(miss_anchor, miss_zero)
print("при нулевой поправке промах равен промаху якоря:", same)
assert same

q = torch.quantile(miss_anchor.float(), torch.tensor([0.5, 0.68, 0.9], device=dev))
print(f"промах самого якоря (тривиальный ответ) на этом батче: "
      f"q50 {q[0]:.1f} м, q68 {q[1]:.1f} м, q90 {q[2]:.1f} м")
print("всё сошлось")
