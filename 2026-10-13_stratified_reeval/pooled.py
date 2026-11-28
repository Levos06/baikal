"""Метрика по стратифицированной выборке целиком: все хиты трёх равных частей вместе, без весов."""
import json
import sys
import numpy as np

sys.path.insert(0, "/home/levos/experiments/2026-10-13_stratified_reeval")
from analyze_strat import Curve, GROUPS, PRED  # noqa: E402

meta = np.load(f"{PRED}/_meta.npz")
y, typ, ev = meta["y"], meta["typ"], meta["ev"]
summ = json.load(open(f"{PRED}/../summary.json"))
print("доля сигнальных хитов по типам:",
      {n: round(float(y[typ == k].sum() / y.sum()), 3) for k, n in [(0, "muatm"), (1, "nuatm"), (2, "nue2")]})
print(f"{'группа':12s} {'старое':>8s} {'стратиф.':>16s} {'смесь train':>12s}")
for g, ts in GROUPS.items():
    pooled = [Curve(np.load(f"{PRED}/{t}.npz")["p"], y, np.ones(len(y)), ev).p_at_r() for t in ts]
    old = [summ["val"][t]["old"] for t in ts]
    mix = [summ["val"][t]["mix"] for t in ts]
    print(f"{g:12s} {np.mean(old):8.4f} {np.mean(pooled):9.4f} ±{np.std(pooled, ddof=1):.4f} {np.mean(mix):12.4f}")
