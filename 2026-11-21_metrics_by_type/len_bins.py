# -*- coding: utf-8 -*-
# Зависимость угловой ошибки от длины трека (по поэвентным дампам v2_*.npz).
# Бины длины: <100, 100-150, 150-200, 200-300, >300 м. Медианы по полным выборкам.
import os, sys
import numpy as np

sys.path.insert(0, os.path.expanduser("~/baikal/scripts"))

D = "/tmp"
RUNS = [
    ("v2_lad0.npz",  "контроль (s0)",      None),
    ("v2_tptres.npz","три точки + t_res",  EMBER) if False else ("v2_tptres.npz", "три точки + t_res", "#C97152"),
    ("v2_tp3.npz",   "три точки",          "#334565"),
    ("v2_pt.npz",    "поперечный промах",  "#4A74A4"),
    ("v2_pl.npz",    "между прямыми",      "#69ACC6"),
]
BINS = [(0, 100), (100, 150), (150, 200), (200, 300), (300, 10_000)]
BNAMES = ["<100", "100-150", "150-200", "200-300", ">300"]

def med_by_bin(ang, lens, lo, hi):
    m = (lens >= lo) & (lens < hi)
    if m.sum() < 10:
        return float("nan"), int(m.sum())
    return float(np.median(ang[m])), int(m.sum())

print(f"{'сеть':<22}" + "".join(f"{b:>10}" for b in BNAMES))
rows = {}
for f, name, color in RUNS:
    p = os.path.join(D, f)
    if not os.path.exists(p):
        print(f"{name:<22}  (нет дампа)")
        continue
    z = np.load(p)
    ang, lens = z["ang"], z["lens"]
    vals = []
    for lo, hi in BINS:
        v, n = med_by_bin(ang, lens, lo, hi)
        vals.append(f"{v:7.2f} ({n:4d})" if np.isfinite(v) else f"{'---':>11}")
    rows[name] = vals
    print(f"{name:<22}" + "".join(f"{v:>10}" for v in vals))
