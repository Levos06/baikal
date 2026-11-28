"""Данные для двух картинок к разговору: разбор отдельных событий и распределение ошибки.

(1) Несколько характерных событий val: хиты в физических координатах, заряд, истинная метка, оставил ли их
фильтр, истинное и предсказанное направление, угловая ошибка. Берётся лучший рецепт — мягкий фильтр
(`dir_softfilter_s0`, порог 0.01).
(2) Кумулятивные кривые угловой ошибки — из готового разбора по корзинам (bins_*.npz): доля событий,
уложившихся в заданный угол, по всем событиям, в кате и на уверенной половине по σ.
Результат — JSON рядом со скриптом; рисование уже локально.
Запуск: python3 event_picks.py
"""
import json
import re

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

HERE = "/home/levos/experiments/2026-10-21_soft_filter_direction"
TAG, THR = "dir_softfilter_s0", 0.01
NORM = (1385.5889, 40.128475, 39.014675, 154.53514)
N_SCAN = 2000                      # сколько событий val просмотреть в поисках характерных

import sys  # noqa: E402
sys.argv = sys.argv[:1]
sys.path.insert(0, HERE)
from train_direction import (DATA_DIR, DirLoopedMPNN, STATS_PATH, add_centered, add_features_21_norm,  # noqa
                             append_master_vertex, angle_rad, fixed_val_set, load_signal_noise,
                             with_k_edges, filter_batch, run_batch)

dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
st = torch.load(STATS_PATH, weights_only=True)
means, stds = st["means"].to(dev), st["stds"].to(dev)
hdr = open(f"{HERE}/train_{TAG}.log", encoding="utf-8").readline()
g = lambda k, d="": (re.search(rf"{k}=(\S+)", hdr) or [None, d])[1]  # noqa: E731
model = DirLoopedMPNN(int(g("layers")), int(g("loops")), in_ch=25, aux_hit=True, nll=True,
                      fc=g("fc", "last"), fc_period=int(g("fc_period", "0")),
                      phys_edges=g("phys_edges") == "True").to(dev)
model.load_state_dict(torch.load(f"{HERE}/checkpoints/best_{TAG}.pt", map_location=dev)); model.eval()
fm = load_signal_noise("fclast_L2_N3", dev)

# события val вне фиксированной выборки, по которой выбиралась эпоха
import glob  # noqa: E402
ev = []
for p in sorted(glob.glob(f"{DATA_DIR}/val/*.pt")):
    ev.extend(torch.load(p, weights_only=False)[4800:4800 + N_SCAN // 8])
    if len(ev) >= N_SCAN:
        break
ev = [with_k_edges(e) for e in ev[:N_SCAN]]

rows = []
with torch.no_grad():
    for b in DataLoader(ev, batch_size=32, shuffle=False):
        raw = b.to_data_list()
        fb, _ = filter_batch(fm, b.clone(), dev, means, stds, THR)
        if fb is None:
            continue
        kept_list = fb.to_data_list()
        _, res = run_batch(model, fb, dev, means, stds, centered=True)
        outs = res[0] if isinstance(res, tuple) else res
        pred = F.normalize(outs[-1][:, :3].double(), dim=1).cpu()
        sig = outs[-1][:, 3].exp().sqrt().cpu() if outs[-1].size(1) > 3 else torch.zeros(len(pred))
        n_true = torch.stack([d.n.view(3) for d in kept_list]).double()
        err = torch.rad2deg(angle_rad(pred, n_true)).numpy()
        # сопоставление с исходными событиями: filter_batch сохраняет порядок и выкидывает целиком
        ki = 0
        for d in raw:
            x = d.x.numpy().astype(np.float64)
            y = d.y.numpy().astype(np.int64)
            if ki >= len(kept_list):
                break
            k = kept_list[ki]
            if int(k.x.size(0)) > int(d.x.size(0)) or not np.isclose(float(k.n.view(3)[0]), float(d.n.view(3)[0])):
                continue
            # какие хиты остались: сверка по времени (времена внутри события уникальны)
            tk = set(np.round(k.x.numpy()[:, 1].astype(np.float64), 9))
            keep = np.array([round(float(v), 9) in tk for v in x[:, 1]])
            strings = np.round(x[:, 2] / 0.03).astype(int) * 1000 + np.round(x[:, 3] / 0.03).astype(int)
            nstr = len(np.unique(strings[y == 1]))
            rows.append(dict(
                q=(x[:, 0] * 3.79 + 1.31).tolist(), t=(x[:, 1] * NORM[0]).tolist(),
                xyz=[(x[:, 2] * NORM[1]).tolist(), (x[:, 3] * NORM[2]).tolist(), (x[:, 4] * NORM[3]).tolist()],
                y=y.tolist(), keep=keep.astype(int).tolist(),
                n_true=[float(v) for v in d.n.view(3)], n_pred=[float(v) for v in pred[ki]],
                err=float(err[ki]), sigma=float(sig[ki]), nsig=int(y.sum()), nstr=int(nstr),
                typ=int(d.typ), energy=float(d.energy)))
            ki += 1
        if len(rows) > 600:
            break

print(f"событий с предсказанием: {len(rows)}")
cut = [r for r in rows if r["nsig"] > 8 and r["nstr"] >= 2]
print(f"в кате: {len(cut)}; медиана ошибки в кате {np.median([r['err'] for r in cut]):.2f}°")


def pick(pool, key, n=1):
    return sorted(pool, key=key)[:n]


picks = []
rich = [r for r in cut if r["nstr"] >= 4]
picks += pick(rich, lambda r: r["err"])                                  # лучшее богатое событие
picks += pick([r for r in cut if r["nstr"] >= 3], lambda r: abs(r["err"] - 2.5))   # типичное в кате
picks += pick([r for r in rows if r["nstr"] == 1], lambda r: abs(r["err"] - 35))   # одна гирлянда
picks += pick([r for r in cut], lambda r: -r["err"])                     # худшее в кате
json.dump(dict(events=picks,
               all_err=[r["err"] for r in rows], cut_err=[r["err"] for r in cut],
               cut_sigma=[r["sigma"] for r in cut]),
          open(f"{HERE}/event_picks.json", "w"), ensure_ascii=False)
for r in picks:
    print(f"  выбрано: ошибка {r['err']:.1f}°, сигнальных хитов {r['nsig']}, гирлянд {r['nstr']}, "
          f"тип {r['typ']}, энергия {r['energy']:.0f}")
