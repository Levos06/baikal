"""Сколько информации о «сигнал/шум» несут признаки ОДНОГО хита в v1 и v2 — без графа.
Повод: GATv2 (нет признаков рёбер) на v2 хуже v1 на ~0.011 на ШАЛ и nuatm (2026-10-19_gat_fc_last_k4_v2), а петля с
рёбрами — вровень. Если бустинг на признаках хита v1 лучше, чем на v2, значит v2 что-то потерял; затем — v2 плюс каждый
признак v1 по одному: какой возвращает разницу.
Данные: train — смесь (data_processed_50k/train), оценка — val направления (нейтрино) и старый val (ШАЛ); не test.
Метрика — P@R0.95 по хитам. Бустинг — HistGradientBoostingClassifier, одинаковые гиперпараметры.
"""
import glob, random, sys
import numpy as np, torch
from torch_geometric.loader import DataLoader
from sklearn.ensemble import HistGradientBoostingClassifier
sys.path.insert(0, "/home/levos/experiments/2026-09-22_mpnn_loop_k4")
sys.path.insert(0, "/home/levos/experiments/2026-10-18_features_v2")
from train_loop import add_features_21_norm, STATS_PATH, calculate_metrics  # noqa: E402  (v1, только чтение)
import features_v2 as F2  # noqa: E402

torch.set_num_threads(8); random.seed(0)
st1 = torch.load(STATS_PATH, weights_only=True)
st2 = torch.load("/home/levos/experiments/tools/feat_stats_v2.pt", weights_only=False)
V1N = ["q", "t", "x", "y", "z", "s2", "dt", "dr", "r_xy", "phi", "rho", "cosTheta", "tof", "mean_dist_neigh",
       "neigh_charge", "q_rel_mean", "cos_alpha", "hits_on_string", "z_span", "n_hits", "duration"]
V2N = ["logq", "t", "x", "y", "z"] + F2.HIT_NAMES


def k_edges(e, k=4):
    n = e.x.size(0); i = np.arange(n); m = (np.abs(i[:, None] - i) <= k) & (i[:, None] != i)
    e.edge_index = torch.from_numpy(np.array(np.where(m))).long(); return e


def feats(events):
    X1, X2, Y = [], [], []
    for b in DataLoader([k_edges(e) for e in events], batch_size=256):
        X1.append(add_features_21_norm(b.clone(), st1["means"], st1["stds"]).x.numpy())
        X2.append(F2.add_features_v2(b.clone(), st2).x.numpy()); Y.append(b.y.numpy())
    return np.concatenate(X1), np.concatenate(X2), np.concatenate(Y)


def load(pattern, n, nfiles):
    ev = []
    for f in random.sample(sorted(glob.glob(pattern)), nfiles):
        ev.extend(random.sample(torch.load(f, weights_only=False), n // nfiles))
    return ev


tr = feats(load("/home/levos/experiments/data_processed_50k/train/*.pt", 12000, 4))
te = {"ШАЛ (старый val)": feats(load("/home/levos/experiments/data_processed_50k/val/*.pt", 3000, 1)),
      "нейтрино (val направления)": feats(load("/home/levos/experiments/data_direction_nu/val/*.pt", 3000, 1))}
print(f"обучение: хитов {len(tr[2])}, сигнал {tr[2].mean():.3f}", flush=True)


def score(Xtr, Xte_list):
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, max_leaf_nodes=63, random_state=0)
    clf.fit(Xtr, tr[2])
    return [calculate_metrics(y, clf.predict_proba(X)[:, 1])[2] for X, y in Xte_list]


def show(name, Xtr, Xte):
    r = score(Xtr, Xte); print(f"  {name:34s} " + "  ".join(f"{v:.4f}" for v in r), flush=True); return r


print("P@R0.95 по хитам:", " / ".join(te))
r1 = show("v1 (21)", tr[0], [(t[0], t[2]) for t in te.values()])
r2 = show("v2 (24)", tr[1], [(t[1], t[2]) for t in te.values()])
print("-- v2 + один признак v1:")
for j, n in enumerate(V1N[5:], start=5):
    show(f"v2 + v1:{n}", np.c_[tr[1], tr[0][:, j]], [(np.c_[t[1], t[0][:, j]], t[2]) for t in te.values()])
print("-- v1 без одного признака (что v1 теряет):")
for j, n in enumerate(V1N[5:], start=5):
    keep = [i for i in range(21) if i != j]
    show(f"v1 − {n}", tr[0][:, keep], [(t[0][:, keep], t[2]) for t in te.values()])
