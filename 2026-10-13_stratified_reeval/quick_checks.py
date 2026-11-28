"""Проверки 1, 4, 5 из PLAN.md, раздел 10."""
import glob
import sys
import numpy as np
import torch

sys.path.insert(0, "/home/levos/experiments/2026-09-22_mpnn_loop_k4")
from train_loop import calculate_metrics  # noqa: E402

PRED = "/home/levos/experiments/2026-10-13_stratified_reeval/preds"
TYPES = [(0, "ШАЛ (muatm)"), (1, "атм. нейтрино (nuatm)"), (2, "астроф. нейтрино (nue2)")]
meta = np.load(f"{PRED}/_meta.npz")
y, typ = meta["y"].astype(int), meta["typ"]

print("ПРОВЕРКА 1 — оригинальная calculate_metrics (sklearn), база, эпоха 1800")
seeds = ["fclast_L2_N3", "fclast_L2_N3_seed1", "fclast_L2_N3_seed2"]
for k, name in TYPES:
    m = typ == k
    v = [calculate_metrics(y[m], np.load(f"{PRED}/{t}.npz")["p"][m])[2] for t in seeds]
    print(f"  {name:26s} " + "  ".join(f"{x:.4f}" for x in v) + f"   среднее {np.mean(v):.4f} ± {np.std(v, ddof=1):.4f}")

# признаки хитов в том же порядке, что предсказания (шарды по порядку, без перемешивания)
xs = []
for p in sorted(glob.glob("/home/levos/experiments/data_test_strat/test/*.pt")):
    for d in torch.load(p, weights_only=False):
        xs.append(d.x.numpy())
x = np.concatenate(xs)
assert len(x) == len(y), "порядок хитов не совпал с предсказаниями"
q = x[:, 0]

print("\nПРОВЕРКА 4 — тривиальный классификатор: только заряд хита")
for k, name in TYPES:
    m = typ == k
    print(f"  {name:26s} P@R0.95 = {calculate_metrics(y[m], q[m])[2]:.4f}")

print("\nПРОВЕРКА 5 — шумовые и сигнальные хиты по типам (заряд — в нормированных единицах)")
ev = meta["ev"]
for k, name in TYPES:
    m = typ == k
    n_ev = len(np.unique(ev[m]))
    qn, qs = q[m & (y == 0)], q[m & (y == 1)]
    print(f"  {name:26s} хитов/событие {m.sum() / n_ev:5.1f}, сигнальных {(m & (y == 1)).sum() / n_ev:4.1f}, "
          f"доля шума {np.mean(y[m] == 0):.3f}")
    print(f"  {'':26s} заряд шума: медиана {np.median(qn):+.3f}, 90% {np.percentile(qn, 90):+.3f}, 99% {np.percentile(qn, 99):+.3f}")
    print(f"  {'':26s} заряд сигн.: медиана {np.median(qs):+.3f}, 90% {np.percentile(qs, 90):+.3f}, 99% {np.percentile(qs, 99):+.3f}")
