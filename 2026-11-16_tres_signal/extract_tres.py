#!/usr/bin/env python3
"""Вытащить t_res для событий НАШЕГО ката (val) и сложить рядом с признаками хитов.

Считается на кластере 62, где лежит нормированный файл. Карту не трогает — только процессор.
Сначала ДОКАЗЫВАЕТСЯ выравнивание шардов и h5, потом берутся числа; не совпало — выход с ошибкой.
"""
import glob, sys
import numpy as np, h5py, torch

H5 = "/home3/ivkhar/Baikal/data/normed/baikal_mc2020_multi_split_0924mid_eq_norm.h5"
SHARDS = "/home/levos/experiments/data_direction_cutnet/val/shard_*.pt"
OUT = "/home/levos/experiments/2026-11-16_tres_signal/tres_val.npz"

f = h5py.File(H5, "r")
g = f["val"]
starts = np.asarray(g["ev_starts"]["data"][:]).reshape(-1)
data = g["data"]["data"]
tres = g["t_res"]["data"]
labels = g["labels"]["data"]
mean = np.asarray(f["norm_param"]["mean"][:], dtype=np.float64)
std = np.asarray(f["norm_param"]["std"][:], dtype=np.float64)
print(f"val: событий {len(starts)-1}, хитов {starts[-1]}", flush=True)
print(f"t_res: shape {tres.shape} dtype {tres.dtype}", flush=True)

evs = []
for p in sorted(glob.glob(SHARDS)):
    evs += torch.load(p, map_location="cpu", weights_only=False)
print(f"событий в наших шардах ката: {len(evs)}", flush=True)

# ---- 0. ДОКАЗАТЕЛЬСТВО ВЫРАВНИВАНИЯ -------------------------------------------------
rng = np.random.default_rng(0)
probe = rng.choice(len(evs), size=40, replace=False)
worst_x, worst_lab, bad_len = 0.0, 0, 0
for i in probe:
    e = evs[int(i)]
    eid = int(np.asarray(e.eid).reshape(-1)[0])
    a, b = int(starts[eid]), int(starts[eid + 1])
    xs = np.asarray(e.x, dtype=np.float64)
    if b - a != xs.shape[0]:
        bad_len += 1
        continue
    worst_x = max(worst_x, float(np.abs(np.asarray(data[a:b], dtype=np.float64) - xs).max()))
    worst_lab = max(worst_lab, int(np.abs(np.asarray(labels[a:b]).reshape(-1)
                                          - np.asarray(e.lab).reshape(-1)).max()))
print(f"ВЫРАВНИВАНИЕ на 40 событиях: расхождений по длине {bad_len}, "
      f"макс |Δx| {worst_x:.3e}, макс |Δlab| {worst_lab}", flush=True)
if bad_len or worst_x > 1e-5 or worst_lab != 0:
    sys.exit("ВЫРАВНИВАНИЕ НЕ ДОКАЗАНО — числа не считаю")

# ---- сбор ---------------------------------------------------------------------------
cols = {k: [] for k in ("eid", "q", "t", "x", "y", "z", "lab", "tres", "ev_i", "nhit")}
dirs = []
for j, e in enumerate(evs):
    eid = int(np.asarray(e.eid).reshape(-1)[0])
    a, b = int(starts[eid]), int(starts[eid + 1])
    xs = np.asarray(e.x, dtype=np.float64)
    if b - a != xs.shape[0]:
        sys.exit(f"длина разошлась на событии {eid}")
    phys = xs * std + mean                      # q, t(нс), x(м), y(м), z(м)
    n = b - a
    cols["eid"].append(np.full(n, eid, np.int64))
    cols["ev_i"].append(np.full(n, j, np.int64))
    cols["nhit"].append(np.full(n, n, np.int64))
    for k, c in zip(("q", "t", "x", "y", "z"), range(5)):
        cols[k].append(phys[:, c])
    cols["lab"].append(np.asarray(labels[a:b], dtype=np.int64).reshape(-1))
    cols["tres"].append(np.asarray(tres[a:b], dtype=np.float64).reshape(-1))
    dirs.append(np.asarray(e.n, dtype=np.float64).reshape(3))
    if j % 1000 == 0:
        print(f"  событий обработано {j}", flush=True)

out = {k: np.concatenate(v) for k, v in cols.items()}
out["dir"] = np.stack(dirs)
np.savez_compressed(OUT, **out)
print(f"\nсохранено: {OUT}, хитов {len(out['tres'])}, событий {len(dirs)}")
print(f"t_res сырой: медиана {np.median(out['tres']):.3f}, "
      f"мин {out['tres'].min():.1f}, макс {out['tres'].max():.1f}")
sig = out["lab"] != 0
print(f"сигнальных хитов {sig.sum()} ({100*sig.mean():.1f} %), шумовых {(~sig).sum()}")
print(f"медиана |t_res|: сигнал {np.median(np.abs(out['tres'][sig])):.2f} нс, "
      f"шум {np.median(np.abs(out['tres'][~sig])):.1f} нс")
