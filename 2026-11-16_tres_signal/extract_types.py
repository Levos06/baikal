#!/usr/bin/env python3
"""Тип события (nuatm / nue2) для каждого события наших шардов — в том же порядке, что в tres_val.npz."""
import glob, numpy as np, torch
evs = []
for p in sorted(glob.glob("/home/levos/experiments/data_direction_cutnet/val/shard_*.pt")):
    evs += torch.load(p, map_location="cpu", weights_only=False)
typ = np.array([int(np.asarray(e.typ).reshape(-1)[0]) for e in evs], dtype=np.int64)
eid = np.array([int(np.asarray(e.eid).reshape(-1)[0]) for e in evs], dtype=np.int64)
np.savez("/home/levos/experiments/2026-11-16_tres_signal/types_val.npz", typ=typ, eid=eid)
print("событий", len(typ), "значения typ:", dict(zip(*np.unique(typ, return_counts=True))))
