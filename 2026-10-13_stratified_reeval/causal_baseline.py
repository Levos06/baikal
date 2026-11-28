"""Проверка 4б (добавлена ПОСЛЕ того, как проверка 4 — заряд — оказалась неразличающей).
Классификатор без обучения: для хита — число других хитов события, причинно с ним связанных:
|Δt| ≤ |Δr| / c_воды + 10 нс. Сигнальные хиты одного трека причинно связаны, шум — случаен."""
import glob
import sys
import numpy as np
import torch

sys.path.insert(0, "/home/levos/experiments/2026-09-22_mpnn_loop_k4")
from train_loop import calculate_metrics  # noqa: E402

STD = np.array([1385.5889, 40.128475, 39.014675, 154.53514])
C = 0.2254                    # м/нс, свет в воде
TOL = 10.0                    # нс
score, ys, typs = [], [], []
for p in sorted(glob.glob("/home/levos/experiments/data_test_strat/test/*.pt")):
    for d in torch.load(p, weights_only=False):
        x = d.x.numpy().astype(np.float64)
        t = x[:, 1] * STD[0]
        r = x[:, 2:5] * STD[1:]
        dt = np.abs(t[:, None] - t[None, :])
        dr = np.sqrt(((r[:, None, :] - r[None, :, :]) ** 2).sum(-1))
        causal = (dt <= dr / C + TOL)
        np.fill_diagonal(causal, False)
        score.append(causal.sum(1))
        ys.append(d.y.numpy()); typs.append(np.full(len(t), int(d.typ)))
s, y, ty = np.concatenate(score).astype(float), np.concatenate(ys), np.concatenate(typs)
for k, name in [(0, "ШАЛ (muatm)"), (1, "атм. нейтрино (nuatm)"), (2, "астроф. нейтрино (nue2)")]:
    m = ty == k
    print(f"  {name:26s} причинный счёт: P@R0.95 = {calculate_metrics(y[m], s[m])[2]:.4f}", flush=True)
