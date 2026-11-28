"""Проверка признаков v2 против v1 на VAL (test не трогаем: по этим числам выбираются признаки).
ШАЛы — старый val сигнал/шум (data_processed_50k/val, целиком ШАЛы); нейтрино — val направления.

1. Корректность: гирлянды по (x, y) в метрах против v1-округления; опора R — сигнал?
2. Распределения после нормировки: среднее, СКО, 1–99 %, max |z| — выбросы.
3. Разделение сигнал/шум: AUC каждого признака хита (v1 и v2); для рёбер — AUC «сигнал–сигнал против
   остальных пар» на временном и на полносвязном графе. AUC < 0.5 переворачиваем: важна сила, не знак.
4. Дубли: |Пирсон| и |Спирмен| между признаками v2 (и с сырыми q, t, x, y, z); флаг при > 0.95.
5. Допуск конуса для cone_frac: AUC при 0, 5, 10, 20 нс.
Запуск: python3 check_v2.py N_PER_SET
"""
import glob
import sys

import numpy as np
import torch
from torch_geometric.loader import DataLoader

sys.path.insert(0, "/home/levos/experiments/2026-10-18_features_v2")
sys.path.insert(0, "/home/levos/experiments/2026-10-13_direction_k4")
sys.path.insert(0, "/home/levos/experiments/2026-09-22_mpnn_loop_k4")
import features_v2 as F2  # noqa: E402
from train_loop import add_features_21_norm, geom_edge_attr_full, STATS_PATH  # noqa: E402
from train_direction import with_k_edges  # noqa: E402

N = int(sys.argv[1])
torch.set_num_threads(10)
V1_NAMES = ["q", "t", "x", "y", "z", "s2", "dt", "dr", "r_xy", "phi", "rho", "cosTheta", "tof", "mean_dist_neigh",
            "neigh_charge", "q_rel_mean", "cos_alpha", "hits_on_string", "z_span", "n_hits", "duration"]
V1_EDGE = ["dt", "dr", "s2", "abs_dt", "tof", "ux", "uy", "uz", "cos_origin", "log_dr", "d_h", "abs_dz"]
st1 = torch.load(STATS_PATH, weights_only=True)
st2 = torch.load("/home/levos/experiments/tools/feat_stats_v2.pt", weights_only=False)


def auc(score, y):
    o = np.argsort(score, kind="mergesort")
    r = np.empty(len(score)); r[o] = np.arange(1, len(score) + 1)
    # средние ранги для равных значений
    s_sorted = score[o]
    _, start, cnt = np.unique(s_sorted, return_index=True, return_counts=True)
    for a, c in zip(start[cnt > 1], cnt[cnt > 1]):
        r[o[a:a + c]] = a + (c + 1) / 2
    n1 = y.sum(); n0 = len(y) - n1
    a = (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    return max(a, 1 - a)


def load(pattern, n):
    ev = []
    for f in sorted(glob.glob(pattern)):
        ev.extend(torch.load(f, weights_only=False))
        if len(ev) >= 3 * n:
            break
    idx = np.random.default_rng(5).choice(len(ev), n, replace=False)
    return [with_k_edges(ev[i]) for i in np.sort(idx)]


sets = {"ШАЛ": load("/home/levos/experiments/data_processed_50k/val/*.pt", N),
        "нейтрино": load("/home/levos/experiments/data_direction_nu/val/*.pt", N)}
for name, ev in sets.items():
    print(f"\n#################### {name}: событий {len(ev)}")
    X1, X2, Y, Et1, Et2, Ety, Ef2, Efy, Ef1, ref_sig, str_ok = [], [], [], [], [], [], [], [], [], [], []
    for b in DataLoader(ev, batch_size=64):
        x5, y = b.x[:, :5].clone(), b.y.numpy()
        b1 = add_features_21_norm(b.clone(), st1["means"], st1["stds"])
        X1.append(b1.x.numpy())
        raw = F2.hit_features_raw(x5, b.batch, b.edge_index)
        X2.append(np.concatenate([F2.input5(x5, st2["logq_mean"], st2["logq_std"]).numpy(), ((raw - st2["hit_means"]) / st2["hit_stds"]).numpy()], 1))
        Y.append(y)
        # опора R: сигнал ли (по событиям с сигналом)
        q = F2.phys(x5)[:, 0]
        for k in range(b.num_graphs):
            s = slice(int(b.ptr[k]), int(b.ptr[k + 1]))
            if y[s].sum():
                ref_sig.append(y[s][int(torch.argmax(q[s]))])
        # гирлянды: v2 (метры, шаг 1 м) против v1 (нормированные, шаг 0.03)
        xyz = F2.phys(x5)[:, 2:5]
        for k in range(b.num_graphs):
            s = slice(int(b.ptr[k]), int(b.ptr[k + 1]))
            a = len({(round(u), round(v)) for u, v in xyz[s, :2].tolist()})
            c = len({(round(u / 0.03), round(v / 0.03)) for u, v in x5[s, 2:4].tolist()})
            str_ok.append(a == c)
        # рёбра временного графа
        ei = b.edge_index
        Et1.append(geom_edge_attr_full(b.x[:, 1:5] if b.x.size(1) == 5 else x5[:, 1:5], ei).numpy())
        Et2.append(((F2.edge_attr_v2(x5, ei) - st2["edge_means"]) / st2["edge_stds"]).numpy())
        Ety.append((y[ei[0].numpy()] == 1) & (y[ei[1].numpy()] == 1))
        # полносвязный граф, подвыборка пар
        fc = F2.fc_edge_index_no_self(b.batch, x5.size(0))[:, : -2 * x5.size(0)]
        sel = torch.randperm(fc.size(1))[: 30 * x5.size(0)]
        fe = fc[:, sel]
        Ef2.append(((F2.edge_attr_v2(x5, fe) - st2["edge_means"]) / st2["edge_stds"]).numpy())
        Ef1.append(geom_edge_attr_full(x5[:, 1:5], fe).numpy())
        Efy.append((y[fe[0].numpy()] == 1) & (y[fe[1].numpy()] == 1))
    X1, X2, Y = np.concatenate(X1), np.concatenate(X2), np.concatenate(Y)
    Et1, Et2, Ety = np.concatenate(Et1), np.concatenate(Et2), np.concatenate(Ety).astype(int)
    Ef1, Ef2, Efy = np.concatenate(Ef1), np.concatenate(Ef2), np.concatenate(Efy).astype(int)
    print(f"хитов {len(Y)}, сигнал {Y.mean():.3f}; опора R (макс. заряд) — сигнал в {np.mean(ref_sig):.1%} событий; "
          f"гирлянды v2 = v1 в {np.mean(str_ok):.2%} событий")
    assert np.isfinite(X2).all() and np.isfinite(Et2).all() and np.isfinite(Ef2).all(), "нечисловые значения в v2"

    print("\n-- хиты v2: распределение после нормировки и AUC сигнал/шум (рядом — AUC аналога в v1)")
    v2_names = ["logq", "t", "x", "y", "z"] + F2.HIT_NAMES
    v1_map = {"logq": "q", "s2_R": "s2", "dt_R": "dt", "dr_R": "dr", "tof_R": "tof",
              "cos_theta": "cosTheta", "mean_dh_neigh": "mean_dist_neigh"}
    for i, n in enumerate(v2_names):
        v = X2[:, i]
        n1 = v1_map.get(n, n)
        a1 = f"{auc(X1[:, V1_NAMES.index(n1)], Y):.3f}" if n1 in V1_NAMES else "  —  "
        print(f"  {n:16s} mean {v.mean():7.3f} std {v.std():7.3f} | 1–99 %: {np.percentile(v, 1):7.2f} .. "
              f"{np.percentile(v, 99):6.2f} | max|z| {np.abs(v).max():7.1f} | AUC v2 {auc(v, Y):.3f}  v1 {a1}")

    for title, A1, A2, yy in (("временной граф", Et1, Et2, Ety), ("полносвязный граф", Ef1, Ef2, Efy)):
        print(f"\n-- рёбра, {title}: пар {len(yy)}, сигнал–сигнал {yy.mean():.3f}; AUC v2 / v1, max|z| v2")
        e_map = {"log_d": "log_dr"}
        for i, n in enumerate(F2.EDGE_NAMES):
            n1 = e_map.get(n, n)
            a1 = f"{auc(A1[:, V1_EDGE.index(n1)], yy):.3f}" if n1 in V1_EDGE else "  —  "
            print(f"  {n:12s} AUC v2 {auc(A2[:, i], yy):.3f}  v1 {a1} | max|z| {np.abs(A2[:, i]).max():7.1f}"
                  f" | 1–99 %: {np.percentile(A2[:, i], 1):6.2f} .. {np.percentile(A2[:, i], 99):6.2f}")

    print("\n-- дубли среди хитов v2 (|r| > 0.95, Пирсон и Спирмен)")
    rk = np.argsort(np.argsort(X2, axis=0), axis=0).astype(float)
    P, S = np.corrcoef(X2.T), np.corrcoef(rk.T)
    found = False
    for i in range(len(v2_names)):
        for j in range(i + 1, len(v2_names)):
            if abs(P[i, j]) > 0.95 or abs(S[i, j]) > 0.95:
                print(f"  {v2_names[i]:14s} ~ {v2_names[j]:14s}  Пирсон {P[i, j]:+.3f}  Спирмен {S[i, j]:+.3f}"); found = True
    if not found:
        print("  нет")
    print("-- дубли среди рёбер v2 (полносвязный граф)")
    rk = np.argsort(np.argsort(Ef2, axis=0), axis=0).astype(float)
    P, S = np.corrcoef(Ef2.T), np.corrcoef(rk.T)
    found = False
    for i in range(len(F2.EDGE_NAMES)):
        for j in range(i + 1, len(F2.EDGE_NAMES)):
            if abs(P[i, j]) > 0.95 or abs(S[i, j]) > 0.95:
                print(f"  {F2.EDGE_NAMES[i]:10s} ~ {F2.EDGE_NAMES[j]:10s}  Пирсон {P[i, j]:+.3f}  Спирмен {S[i, j]:+.3f}"); found = True
    if not found:
        print("  нет")

    print("\n-- допуск конуса для cone_frac")
    for tol in (0.0, 5.0, 10.0, 20.0):
        F2.CONE_TOL = tol
        cf = np.concatenate([F2.hit_features_raw(b.x[:, :5], b.batch, b.edge_index)[:, F2.HIT_NAMES.index("cone_frac")].numpy()
                             for b in DataLoader(ev[: N // 2], batch_size=64)])
        yy = np.concatenate([b.y.numpy() for b in DataLoader(ev[: N // 2], batch_size=64)])
        print(f"  допуск {tol:4.0f} нс: AUC {auc(cf, yy):.3f}")
    F2.CONE_TOL = 5.0
