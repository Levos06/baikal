"""P@R0.95 по типам на стратифицированном test для phys-c и группы E рядом с базой (группа A).
Правило то же, что в PLAN §9: 3 против 3 — диапазоны зёрен не пересекаются; phys-c (одно
зерно) — парная разность с зерном-близнецом базы (seed1) и её 95 % по бутстрепу.
"""
import numpy as np
from analyze_strat import PRED, TYPES, Curve

meta = np.load(f"{PRED}/_meta.npz")
y, typ, ev = meta["y"], meta["typ"], meta["ev"]
n_ev = int(ev.max()) + 1
G = {"A база L2×N3+FC": ["fclast_L2_N3", "fclast_L2_N3_seed1", "fclast_L2_N3_seed2"],
     "E послед. L6+FC": ["seq_L6_fc2", "seq_L6_fc2_seed1", "seq_L6_fc2_seed2"],
     "P phys-c": ["fclast_L2_N3_physc_seed1"]}
cur = {t: {n: Curve(np.load(f"{PRED}/{t}.npz")["p"][typ == k], y[typ == k], np.ones((typ == k).sum()), ev[typ == k])
           for k, n in TYPES.items()} for ts in G.values() for t in ts}
for g, ts in G.items():
    print(g)
    for t in ts:
        print(f"  {t:28s}", " ".join(f"{n} {cur[t][n].p_at_r():.4f}" for n in TYPES.values()))
rng = np.random.default_rng(7)
a, b = "fclast_L2_N3_physc_seed1", "fclast_L2_N3_seed1"
for n in TYPES.values():
    d0 = cur[a][n].p_at_r() - cur[b][n].p_at_r()
    ds = []
    for _ in range(200):
        w = rng.poisson(1.0, n_ev).astype(np.float64)
        ds.append(cur[a][n].p_at_r(w) - cur[b][n].p_at_r(w))
    lo, hi = np.percentile(ds, [2.5, 97.5])
    print(f"phys-c − база seed1, {n}: {d0:+.4f}  [{lo:+.4f}, {hi:+.4f}]")
