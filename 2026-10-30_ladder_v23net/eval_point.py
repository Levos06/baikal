#!/usr/bin/env python3
"""Точка трека по готовым весам: ОБЕ метрики и тривиальный ответ рядом, на вырезке по сети.

Зачем отдельный скрипт. В рассказе 06.11 число точки показывается в двух метриках сразу:
  * поперечный промах  |(p − r₀) × n| / |n|  — то, что оптимизируется у ступени 7;
  * расстояние между прямыми  |Δp·(n×m)| / |n×m|  — формулировка Ивана Вячеславовича.
Первая не даёт скидки за перекос направления, вторая даёт, и разница между ними — часть сюжета,
а не придирка. Поэтому обе считаются одним проходом по одним и тем же событиям, и рядом печатается
тривиальный ответ (точка = центр масс хитов, которые видит сеть) в тех же двух метриках: ступень
обязана побить именно его, а не ноль.

Оба трейнера ступени 7 поддержаны как есть, без правок в них:
  --mode anchor   train_dir_lad_pt.py      поправка к якорю, потеря = поперечный промах;
  --mode scratch  train_dir_lad_ptnaive.py точка с нуля, потеря = расстояние между прямыми.
Как считается предсказанная точка, берётся из того же модуля, что учил веса (см. ниже), — чтобы
соглашение о выходе головы нельзя было перепутать.

Запуск: python3 eval_point.py --mode anchor --weights checkpoints/best_lad_pt_s0.pt
"""
import argparse
import importlib

import torch
from torch_geometric.loader import DataLoader
from torch_geometric.utils import scatter

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["anchor", "scratch"], required=True)
ap.add_argument("--weights", required=True)
ap.add_argument("--data-dir", default="/home/levos/experiments/data_direction_cutnet")
ap.add_argument("--filter", default="fclast_L2_N3_v23_s1")
ap.add_argument("--filter-thr", type=float, default=0.5)
ap.add_argument("--val-size", type=int, default=4800)
ap.add_argument("--batch", type=int, default=48)
ap.add_argument("--device", default="cuda:0")
a = ap.parse_args()

def transverse_miss(p, r0, n):
    """Поперечный промах точки p до прямой (r0, n), метры. Вдоль прямой положение не определено,
    поэтому меряется только поперёк; скидки за перекос направления эта величина не даёт.
    Заведена здесь, а не берётся из модуля тренера: у тренера «с нуля» её нет, а метрика сравнения
    не должна принадлежать одной из сравниваемых формулировок."""
    return torch.linalg.cross(p - r0, n, dim=1).norm(dim=1) / n.norm(dim=1).clamp_min(1e-9)


P = importlib.import_module("train_dir_lad_pt" if a.mode == "anchor" else "train_dir_lad_ptnaive")
P.DATA_DIR = a.data_dir
dev = torch.device(a.device)

model = P.DirLoopedMPNN(2, 3, grad_ckpt=False, keep_input=False, in_ch=P.IN_DIM + 4,
                        aux_hit=True, nll=True, fc="last", fc_period=0, predict_point=True).to(dev)
model.load_state_dict(torch.load(a.weights, map_location="cpu"), strict=True)
model.eval()
print(f"веса {a.weights}, режим {a.mode}, параметров {sum(p.numel() for p in model.parameters())}",
      flush=True)

fmodel = P.load_signal_noise(a.filter, dev)
events = P.fixed_val_set(a.val_size)
kept, st = [], [0, 0, 0]
for b in DataLoader(events, batch_size=a.batch, shuffle=False):
    fb, s_ = P.filter_batch(fmodel, b, dev, a.filter_thr)
    st = [x + y for x, y in zip(st, s_)]
    if fb is not None:
        kept.extend(fb.to_data_list())
print(f"фильтр {a.filter} p>{a.filter_thr}: на val оставлено событий {len(kept)}/{len(events)}, "
      f"сигнала сохранено {st[0] / st[1]:.3f}, чистота оставленного {st[0] / max(st[2], 1):.3f}",
      flush=True)

r0_table = P.load_r0("val")
cols = {k: [] for k in ("пром_сеть", "лин_сеть", "пром_якорь", "лин_якорь", "угол")}
with torch.no_grad():
    for batch in DataLoader(kept, batch_size=a.batch, shuffle=False):
        # тривиальный ответ считается ДО featurize: там колонки x подменяются признаками.
        # У трейнера «с нуля» якоря на батче нет вообще — он ему не нужен, — поэтому центр масс
        # считается здесь одинаково для обоих режимов, а в режиме якоря ещё и сверяется с его
        # собственным якорем: расхождение означало бы, что метрика считается не от того ответа.
        pos_m = batch.x[:, 2:5].to(dev) * P.NORM_STD[1:4].to(dev)
        p_triv = scatter(pos_m, batch.batch.to(dev), dim=0, reduce="mean").double()
        batch, res = P.run_batch(model, batch, dev, centered=True)
        if a.mode == "anchor":
            assert torch.allclose(p_triv, batch.anchor.double(), atol=1e-4), "якорь разошёлся"
        outs = res[0] if isinstance(res, tuple) else res
        out = outs[-1]
        tgt = r0_table[batch.eid.cpu()].to(dev)
        good = ~torch.isnan(tgt[:, 0])
        if not good.any():
            continue
        n_true = batch.n.double()
        n_pred = out[:, :3].double()
        n_hat = n_pred / n_pred.norm(dim=1, keepdim=True).clamp_min(1e-9)
        raw = out[:, -3:].double() * P.POINT_SCALE
        if a.mode == "anchor":
            p_pred = batch.anchor.double() + raw
        else:
            # соглашение трейнера «с нуля»: выход головы — точка, снесённая на перпендикуляр
            p_pred = raw - (raw * n_hat).sum(1, keepdim=True) * n_hat
        g, r, nt = good, tgt.double(), n_true
        cols["пром_сеть"].append(transverse_miss(p_pred[g], r[g], nt[g]))
        cols["пром_якорь"].append(transverse_miss(p_triv[g], r[g], nt[g]))
        for key, p in (("лин_сеть", p_pred), ("лин_якорь", p_triv)):
            dp, cr = p[g] - r[g], torch.linalg.cross(n_hat[g], nt[g], dim=1)
            nc = cr.norm(dim=1)
            skew = (dp * cr).sum(1).abs() / nc.clamp_min(1e-6)
            para = torch.linalg.cross(dp, nt[g], dim=1).norm(dim=1) / nt[g].norm(dim=1).clamp_min(1e-6)
            cols[key].append(torch.where(nc > 1e-3, skew, para))
        cos = (n_hat[g] * nt[g] / nt[g].norm(dim=1, keepdim=True)).sum(1).clamp(-1, 1)
        cols["угол"].append(torch.rad2deg(torch.arccos(cos)))

n_ev = sum(x.numel() for x in cols["пром_сеть"])
print(f"событий с меткой точки: {n_ev}")
qs = torch.tensor([0.5, 0.68, 0.9], device=dev, dtype=torch.float64)
print(f"{'величина':<12} {'q50':>8} {'q68':>8} {'q90':>8}")
for key in ("пром_сеть", "пром_якорь", "лин_сеть", "лин_якорь", "угол"):
    v = torch.cat(cols[key])
    q = torch.quantile(v, qs)
    unit = "°" if key == "угол" else "м"
    print(f"{key:<12} {q[0]:8.3f} {q[1]:8.3f} {q[2]:8.3f}  {unit}")
print("пром_* — поперечный промах; лин_* — расстояние между прямыми; *_якорь — тривиальный ответ")
