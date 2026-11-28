#!/usr/bin/env python3
# Подписывает части (и сезоны) к поэвентному дампу: eid -> строка ev_ids нейтринной подвыборки
# val -> part -> сезон-цифра (1 = 2019, 2 = 2020, 3 = 2021; обоснование в NOTES.md).
# Встроенный контроль: префикс строки обязан совпасть с typ дампа (0 = nuatm, 1 = nue2).
import sys, collections
import h5py
import numpy as np

H5 = "/home3/ivkhar/Baikal/data/normed/baikal_mc2020_multi_split_0924mid_eq_norm.h5"
SEASON = {"1": 2019, "2": 2020, "3": 2021}

with h5py.File(H5, "r") as f:
    ids = np.array([x.decode() for x in f["val/ev_ids/data"][:]])
keep = np.array([s.startswith(("nuatm_", "nue2_")) for s in ids])
neu = ids[keep]
print(f"нейтринных строк в val: {len(neu)}")

for path in sys.argv[1:]:
    z = dict(np.load(path))
    eid = z["eid"]
    assert eid.max() < len(ids), f"{path}: eid {eid.max()} вне val-ветви ({len(ids)})"
    strs = ids[eid]
    pref = np.array([1 if s.startswith("nue2_") else 0 for s in strs])
    assert (pref == z["typ"]).all(), f"{path}: префикс ev_ids расходится с typ"
    parts = np.array([int(s.split("_")[1]) for s in strs])
    season = np.array([SEASON.get(str(p)[0], -1) for p in parts])
    z["part"] = parts
    z["season"] = season
    np.savez(path, **z)
    cnt = collections.Counter(season.tolist())
    print(f"{path}: сезоны {dict(sorted(cnt.items()))}, части: {sorted(set(parts.tolist()))}")
