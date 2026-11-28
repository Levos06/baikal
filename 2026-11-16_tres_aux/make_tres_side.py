#!/usr/bin/env python3
"""Боковые файлы t_res к существующим шардам ката — по одному .npy на шард, в том же порядке.

Зачем так, а не новые шарды на 62: нормированный h5 лежит только на 62, а считать будем на 64;
боковые файлы — это ~330 МБ вместо 5.2 ГБ переливания. Шарды при этом не трогаются вовсе.

Проверки (до записи): у КАЖДОГО события число хитов в шарде обязано совпасть с длиной куска
h5, а на случайной выборке событий дополнительно сверяются сами пять колонок признаков.
"""
import glob, os, sys, time
import numpy as np, h5py, torch

H5 = "/home3/ivkhar/Baikal/data/normed/baikal_mc2020_multi_split_0924mid_eq_norm.h5"
SRC = "/home/levos/experiments/data_direction_cutnet"
OUT = "/home/levos/experiments/tres_side"

f = h5py.File(H5, "r")
for split in ("val", "train"):
    g = f[split]
    starts = np.asarray(g["ev_starts"]["data"][:]).reshape(-1)
    t0 = time.time()
    print(f"\n=== {split}: читаю t_res целиком ({g['t_res']['data'].shape[0]} хитов) ===", flush=True)
    tres = np.asarray(g["t_res"]["data"][:], dtype=np.float32)
    print(f"    прочитано за {time.time()-t0:.0f} с", flush=True)
    data = g["data"]["data"]

    os.makedirs(os.path.join(OUT, split), exist_ok=True)
    rng = np.random.default_rng(7)
    checked, worst = 0, 0.0
    n_ev_total, n_hit_total = 0, 0
    for p in sorted(glob.glob(os.path.join(SRC, split, "shard_*.pt"))):
        evs = torch.load(p, map_location="cpu", weights_only=False)
        chunks = []
        for e in evs:
            eid = int(np.asarray(e.eid).reshape(-1)[0])
            a, b = int(starts[eid]), int(starts[eid + 1])
            nh = int(e.x.shape[0])
            if b - a != nh:
                sys.exit(f"ДЛИНА РАЗОШЛАСЬ: {p}, eid {eid}: {b-a} в h5 против {nh} в шарде")
            chunks.append(tres[a:b])
            if rng.random() < 0.004:        # редкая, но настоящая сверка самих признаков
                worst = max(worst, float(np.abs(np.asarray(data[a:b], dtype=np.float64)
                                                - np.asarray(e.x, dtype=np.float64)).max()))
                checked += 1
        arr = np.concatenate(chunks).astype(np.float32)
        np.save(os.path.join(OUT, split, os.path.basename(p).replace(".pt", ".npy")), arr)
        n_ev_total += len(evs); n_hit_total += len(arr)
        if n_ev_total % 50000 < len(evs):
            print(f"    {os.path.basename(p)}: событий всего {n_ev_total}, хитов {n_hit_total}", flush=True)
    print(f"--- {split}: событий {n_ev_total}, хитов {n_hit_total}; "
          f"сверено признаками {checked} событий, макс |Δx| {worst:.3e}", flush=True)
    if worst > 1e-5:
        sys.exit("ПРИЗНАКИ НЕ СОШЛИСЬ")
    del tres
print("\nготово")
