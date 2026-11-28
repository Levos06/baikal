"""Проверка v2.3 до обучения: (1) бустинг по признакам одного хита — v1, v2.2, v2.3 (как в
2026-10-20_hit_feature_info); ожидание — v2.3 ≥ v2.2 + оба возвращённых признака; (2) дубли |r| > 0.95 новых признаков
с остальными; (3) распределения новых признаков после нормировки (выбросы)."""
import glob, random, sys
import numpy as np, torch
from torch_geometric.loader import DataLoader
from sklearn.ensemble import HistGradientBoostingClassifier
sys.path.insert(0, "/home/levos/experiments/2026-09-22_mpnn_loop_k4")
sys.path.insert(0, "/home/levos/experiments/2026-10-18_features_v2")
sys.path.insert(0, "/home/levos/experiments/2026-10-20_features_v23")
from train_loop import add_features_21_norm, STATS_PATH, calculate_metrics  # noqa: E402
import features_v2 as F2  # noqa: E402
import features_v23 as F3  # noqa: E402
torch.set_num_threads(8); random.seed(0)
st1 = torch.load(STATS_PATH, weights_only=True)
st2 = torch.load("/home/levos/experiments/tools/feat_stats_v2.pt", weights_only=False)
st3 = torch.load("/home/levos/experiments/tools/feat_stats_v23.pt", weights_only=False)


def k_edges(e, k=4):
    n = e.x.size(0); i = np.arange(n); m = (np.abs(i[:, None] - i) <= k) & (i[:, None] != i)
    e.edge_index = torch.from_numpy(np.array(np.where(m))).long(); return e


def feats(events):
    X1, X2, X3, Y = [], [], [], []
    for b in DataLoader([k_edges(e) for e in events], batch_size=256):
        X1.append(add_features_21_norm(b.clone(), st1["means"], st1["stds"]).x.numpy())
        X2.append(F2.add_features_v2(b.clone(), st2).x.numpy()); X3.append(F3.add_features_v2(b.clone(), st3).x.numpy())
        Y.append(b.y.numpy())
    return [np.concatenate(a) for a in (X1, X2, X3, Y)]


def load(pattern, n, nfiles):
    ev = []
    for f in random.sample(sorted(glob.glob(pattern)), nfiles):
        ev.extend(random.sample(torch.load(f, weights_only=False), n // nfiles))
    return ev


tr = feats(load("/home/levos/experiments/data_processed_50k/train/*.pt", 12000, 4))
te = {"ШАЛ": feats(load("/home/levos/experiments/data_processed_50k/val/*.pt", 3000, 1)),
      "нейтрино": feats(load("/home/levos/experiments/data_direction_nu/val/*.pt", 3000, 1))}
print("P@R0.95 по хитам (бустинг):", " / ".join(te))
for name, j in (("v1", 0), ("v2.2", 1), ("v2.3", 2)):
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, max_leaf_nodes=63, random_state=0).fit(tr[j], tr[3])
    print(f"  {name:6s} " + "  ".join(f"{calculate_metrics(t[3], clf.predict_proba(t[j])[:, 1])[2]:.4f}" for t in te.values()), flush=True)
names = ["logq", "t", "x", "y", "z"] + F3.HIT_NAMES
X = np.concatenate([te["ШАЛ"][2], te["нейтрино"][2]])
rk = np.argsort(np.argsort(X, axis=0), axis=0).astype(float)
P, S = np.corrcoef(X.T), np.corrcoef(rk.T)
print("-- дубли новых признаков (|r| > 0.95):")
for n_new in ("t_start", "mean_dist_neigh_w"):
    i = names.index(n_new)
    hits = [(names[j], P[i, j], S[i, j]) for j in range(len(names)) if j != i and (abs(P[i, j]) > 0.95 or abs(S[i, j]) > 0.95)]
    top = sorted(((names[j], P[i, j], S[i, j]) for j in range(len(names)) if j != i), key=lambda r: -abs(r[2]))[:3]
    print(f"  {n_new}: дубли {hits or 'нет'}; ближайшие по Спирмену: " + ", ".join(f"{a} {s:+.2f}" for a, _, s in top))
    v = X[:, i]; print(f"     после нормировки: mean {v.mean():.3f} std {v.std():.3f} max|z| {np.abs(v).max():.1f}")
