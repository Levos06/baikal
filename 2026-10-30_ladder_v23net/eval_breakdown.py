#!/usr/bin/env python3
"""Разбивки ошибки направления: по типу, по энергии, по длине трека и полная кривая отбора по σ.

Пункт 8 поручения Ивана Вячеславовича 23.10: «везде отдельно nuatm и nue2; зависимость ошибки от
энергии; зависимость ошибки от длины трека (максимальное расстояние между сигнальными ОМ); кривая
отбора в его форме — порог σ от ∞ к 0, по осям доля оставленных событий и медианная/максимальная
ошибка». Медианы по типам и одна точка кривой (50 %) пишутся в журнал каждого прогона и уже известны;
здесь считается то, чего в журнале нет.

Один проход по тем же 4800 событиям val, что у всех ступеней лестницы, с теми же весами, фильтром и
порогом. Длина трека и энергия берутся ДО фильтра — по истинным сигнальным хитам события, иначе длина
зависела бы от того, что сеть сигнал/шум выбросила. Ошибка и σ — после фильтра, как учили.

Сохраняет дамп по событиям в npz, чтобы любые другие разбивки считались потом без карты.
Запуск: python3 eval_breakdown.py --weights checkpoints/best_lad_tr_s0.pt --device cpu
"""
import argparse
import importlib

import numpy as np
import torch
from torch_geometric.loader import DataLoader

ap = argparse.ArgumentParser()
ap.add_argument("--weights", required=True)
ap.add_argument("--data-dir", default="/home/levos/experiments/data_direction_cutnet")
ap.add_argument("--filter", default="fclast_L2_N3_v23_s1")
ap.add_argument("--filter-thr", type=float, default=0.5)
ap.add_argument("--val-size", type=int, default=4800)
ap.add_argument("--batch", type=int, default=48)
ap.add_argument("--device", default="cpu")
ap.add_argument("--out", default=None, help="куда положить дамп по событиям (npz)")
a = ap.parse_args()

P = importlib.import_module("train_dir_lad")
P.DATA_DIR = a.data_dir
dev = torch.device(a.device)

model = P.DirLoopedMPNN(2, 3, grad_ckpt=False, keep_input=False, in_ch=P.IN_DIM + 4,
                        aux_hit=True, nll=True, fc="last", fc_period=0).to(dev)
model.load_state_dict(torch.load(a.weights, map_location="cpu"), strict=True)
model.eval()
print(f"веса {a.weights}, параметров {sum(p.numel() for p in model.parameters())}", flush=True)

events = P.fixed_val_set(a.val_size)

# --- то, что считается до фильтра: тип, энергия, длина трека по истинным сигнальным хитам ---
std = P.NORM_STD[1:4]
meta = {}
for e in events:
    pos = e.x[:, 2:5].double() * std.double()
    sig = pos[e.y.bool()]
    if sig.size(0) >= 2:
        L = float(torch.cdist(sig, sig).max())
    else:
        L = 0.0
    meta[int(e.eid)] = (int(e.typ), float(e.energy), L, int(sig.size(0)))
print(f"события: {len(events)}, длина трека посчитана по истинным сигнальным хитам до фильтра",
      flush=True)

fmodel = P.load_signal_noise(a.filter, dev)
kept, st = [], [0, 0, 0]
for b in DataLoader(events, batch_size=a.batch, shuffle=False):
    fb, s_ = P.filter_batch(fmodel, b, dev, a.filter_thr)
    st = [x + y for x, y in zip(st, s_)]
    if fb is not None:
        kept.extend(fb.to_data_list())
print(f"фильтр {a.filter} p>{a.filter_thr}: оставлено событий {len(kept)}/{len(events)}, "
      f"сигнала сохранено {st[0] / st[1]:.3f}, чистота оставленного {st[0] / max(st[2], 1):.3f}",
      flush=True)

eids, errs, logs2 = [], [], []
with torch.no_grad():
    for b in DataLoader(kept, batch_size=a.batch, shuffle=False):
        eid = b.eid.clone()
        batch, res = P.run_batch(model, b, dev, centered=True)
        outs = res[0] if isinstance(res, tuple) else res
        out = outs[-1]
        n_pred, n_true = out[:, :3].double(), batch.n.double()
        n_hat = n_pred / n_pred.norm(dim=1, keepdim=True).clamp_min(1e-9)
        cos = (n_hat * n_true / n_true.norm(dim=1, keepdim=True)).sum(1).clamp(-1, 1)
        errs.append(torch.rad2deg(torch.arccos(cos)).cpu().numpy())
        logs2.append(out[:, 3].double().cpu().numpy())
        eids.append(eid.cpu().numpy())

eid = np.concatenate(eids)
err = np.concatenate(errs)
ls2 = np.concatenate(logs2)
typ = np.array([meta[int(i)][0] for i in eid])
ene = np.array([meta[int(i)][1] for i in eid])
lng = np.array([meta[int(i)][2] for i in eid])
nsig = np.array([meta[int(i)][3] for i in eid])
print(f"событий в дампе: {len(err)}; медиана по всем {np.median(err):.3f}°")

if a.out:
    np.savez(a.out, eid=eid, err=err, logs2=ls2, typ=typ, energy=ene, length=lng, nsig=nsig)
    print("дамп сохранён:", a.out)


def table(title, groups, head):
    print(f"\n{title}")
    print(f"{head:<22} {'событий':>8} {'медиана':>9} {'68 %':>8} {'90 %':>8} {'макс':>9}")
    for name, m in groups:
        if m.sum() == 0:
            continue
        v = err[m]
        q = np.quantile(v, [0.5, 0.68, 0.9])
        print(f"{name:<22} {m.sum():8d} {q[0]:9.3f} {q[1]:8.3f} {q[2]:8.3f} {v.max():9.3f}")


table("Ошибка по типу события", [(f"тип {t}", typ == t) for t in np.unique(typ)], "тип")

edges = [0, 100, 300, 1000, 3000, 10000, 30000, 1e9]
table("Ошибка от энергии (как лежит в шардах)",
      [(f"{lo:g}–{hi:g}" if hi < 1e8 else f">{lo:g}", (ene >= lo) & (ene < hi))
       for lo, hi in zip(edges[:-1], edges[1:])], "энергия")

ledges = [0, 50, 100, 150, 200, 250, 300, 1e9]
table("Ошибка от длины трека (макс. расстояние между сигнальными ОМ, м)",
      [(f"{lo}–{hi} м" if hi < 1e8 else f">{lo} м", (lng >= lo) & (lng < hi))
       for lo, hi in zip(ledges[:-1], ledges[1:])], "длина")

print("\nКривая отбора по σ (порог от ∞ к 0; σ = exp(log σ² / 2), порядок — всё, что нужно)")
print(f"{'доля оставленных':>18} {'событий':>8} {'медиана':>9} {'68 %':>8} {'90 %':>8} {'макс':>9}")
order = np.argsort(ls2)
for frac in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05):
    k = max(int(round(frac * len(err))), 1)
    v = err[order[:k]]
    q = np.quantile(v, [0.5, 0.68, 0.9])
    print(f"{frac:18.2f} {k:8d} {q[0]:9.3f} {q[1]:8.3f} {q[2]:8.3f} {v.max():9.3f}")
print("КОД 0")
