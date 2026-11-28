"""Стратифицированная выборка из test: по 40 000 событий каждого типа, зерно 0.

Test не использовался ни обучением, ни выбором чекпоинтов, ни решениями. Сборка — той же
функцией, что нейтринные шарды направления; она воспроизводит старые шарды сигнал/шум
побитово (300/300, 13.10), так что признаки и разметка у моделей те же, что в обучении.
Типы: 0 = muatm (ШАЛы), 1 = nuatm, 2 = nue2.
"""
import os
import sys
import h5py
import numpy as np

sys.path.insert(0, "/home/levos/experiments/2026-10-13_direction_k4")
import build_direction_shards as B  # noqa: E402

B.TYPES = {b"muatm": 0, b"nuatm": 1, b"nue2": 2}
B.OUT = "/home/levos/experiments/data_test_strat"
N_PER_TYPE, PER_SHARD = 40000, 20000

with h5py.File(B.H5, "r") as f:
    ids = f["test"]["ev_ids"]["data"][:]
typ = np.array([s.split(b"_")[0] for s in ids])
rng = np.random.default_rng(0)
os.makedirs(os.path.join(B.OUT, "test"), exist_ok=True)
k = 0
for t in [b"muatm", b"nuatm", b"nue2"]:
    sel = np.sort(rng.choice(np.where(typ == t)[0], N_PER_TYPE, replace=False))
    for s in range(0, N_PER_TYPE, PER_SHARD):
        print(t.decode(), B.build_shard(("test", k, sel[s:s + PER_SHARD])), flush=True)
        k += 1
