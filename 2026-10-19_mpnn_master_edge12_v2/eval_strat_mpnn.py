"""MPNN + мастер-вершина + признаки рёбер: v1 (оригинальный чекпоинт 2026-06-29_mpnn_master_edge12_full_k4) и v2 (этот
эксперимент) на стратифицированном test — метрика Curve и набор те же, что у главы петель. Эпоха 1800 у обоих (одинаковое
число увиденных событий, batch 48). Порядок хитов сверяется с _meta.npz v1.
"""
import glob, importlib.util, os, sys
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

sys.path.insert(0, "/home/levos/experiments/2026-10-13_stratified_reeval")
from analyze_strat import Curve, TYPES, PRED as PRED_V1  # noqa: E402

HERE = "/home/levos/experiments/2026-10-19_mpnn_master_edge12_v2"
OLD = "/home/levos/experiments/2026-06-29_mpnn_master_edge12_full_k4"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m


V1 = load("mpnn_v1", f"{OLD}/train_mpnn_master_edge12.py")
V2 = load("mpnn_v2", f"{HERE}/train_mpnn_master_edge12_v2.py")
ev = []
for p in sorted(glob.glob("/home/levos/experiments/data_test_strat/test/*.pt")):
    ev.extend(torch.load(p, weights_only=False))
for e in ev:
    n = e.x.size(0); i = np.arange(n)
    m = (np.abs(i[:, None] - i) <= 4) & (i[:, None] != i)
    e.edge_index = torch.from_numpy(np.array(np.where(m))).long()
meta = np.load(f"{PRED_V1}/_meta.npz"); y, typ, evi = meta["y"], meta["typ"], meta["ev"]


def run(mod, feat, in_ch, ckpt, name):
    path = f"{HERE}/preds_{name}.npz"
    if not os.path.exists(path):
        dev = mod.DEVICE
        m = mod.MPNN_MasterVertexEdge_AllLayers(in_ch, 2).to(dev)
        m.load_state_dict(torch.load(ckpt, map_location=dev)); m.eval()
        probs, ys = [], []
        with torch.no_grad():
            for b in DataLoader(ev, batch_size=32, shuffle=False):
                b = feat(b.to(dev))
                x_f, ei, bh, nr = mod.append_master_vertex(b)
                probs.append(F.softmax(m(x_f, ei, bh, nr), 1)[:, 1].cpu().numpy()); ys.append(b.y.cpu().numpy())
        assert np.array_equal(np.concatenate(ys).astype(np.int8), y), "порядок хитов не совпал"
        np.savez(path, p=np.concatenate(probs))
    p = np.load(path)["p"]
    r = [Curve(p[typ == k], y[typ == k], np.ones((typ == k).sum()), evi[typ == k]).p_at_r() for k in TYPES]
    print(f"  {name:22s} " + "  ".join(f"{v:.4f}" for v in r), flush=True)


print("P@R0.95, стратифицированный test:", " / ".join(TYPES.values()))
run(V1, lambda b: V1.add_features_21_norm(b), 21, f"{OLD}/checkpoints/model_mpnn_master_edge12_full_k4_1800.pt", "v1_эпоха1800")
run(V2, lambda b: V2.add_features_v2(b), V2.F2.HIT_DIM, f"{HERE}/checkpoints/mpnn_master_edge12_v2_s0_1800.pt", "v2_эпоха1800")
