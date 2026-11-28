#!/usr/bin/env python3
"""Новый набор шардов = старый + поле tres у каждого события. Старый набор не трогается.

Запускается на 64, где и будет считаться прогон. Боковые файлы t_res (по одному .npy на шард,
в том же порядке событий) собраны на 62 из нормированного h5 — там он только и лежит.
Шарды на 62 и 64 побитово одинаковы, сверено по md5 трёх файлов.

Проверка после записи: у случайных событий x, y, lab, n, eid обязаны совпасть с исходными
побитово, а длина tres — с числом хитов. Не сошлось — выход с ошибкой, набор недостроен.
"""
import glob, os, sys
import numpy as np, torch

SRC = "/home/levos/experiments/data_direction_cutnet"
SIDE = "/home/levos/experiments/tres_side"
DST = "/home/levos/experiments/data_direction_cutnet_tres"

for split in ("val", "train"):
    os.makedirs(os.path.join(DST, split), exist_ok=True)
    shards = sorted(glob.glob(os.path.join(SRC, split, "shard_*.pt")))
    print(f"=== {split}: шардов {len(shards)} ===", flush=True)
    rng = np.random.default_rng(3)
    n_ev = n_hit = n_check = 0
    for p in shards:
        base = os.path.basename(p)
        side = os.path.join(SIDE, split, base.replace(".pt", ".npy"))
        if not os.path.exists(side):
            sys.exit(f"НЕТ БОКОВОГО ФАЙЛА: {side}")
        evs = torch.load(p, map_location="cpu", weights_only=False)
        arr = np.load(side)
        tot = sum(int(e.x.shape[0]) for e in evs)
        if tot != len(arr):
            sys.exit(f"ДЛИНЫ НЕ СОШЛИСЬ в {base}: хитов в шарде {tot}, в боковом файле {len(arr)}")
        off = 0
        for e in evs:
            n = int(e.x.shape[0])
            e.tres = torch.from_numpy(arr[off:off + n].astype(np.float32))
            off += n
        torch.save(evs, os.path.join(DST, split, base))
        n_ev += len(evs); n_hit += tot
        # сверка записанного с исходником на случайной выборке событий
        if rng.random() < 0.05:
            new = torch.load(os.path.join(DST, split, base), map_location="cpu", weights_only=False)
            for i in rng.choice(len(evs), size=min(20, len(evs)), replace=False):
                a, b = evs[int(i)], new[int(i)]
                assert torch.equal(a.x, b.x) and torch.equal(a.y, b.y) and torch.equal(a.lab, b.lab), base
                assert torch.equal(a.n, b.n) and torch.equal(a.eid, b.eid), base
                assert b.tres.shape[0] == b.x.shape[0], base
                n_check += 1
    print(f"    событий {n_ev}, хитов {n_hit}, сверено событий {n_check}", flush=True)
print("готово")
