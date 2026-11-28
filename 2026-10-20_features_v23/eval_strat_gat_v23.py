"""Копия 2026-10-19_gat_fc_last_k4_v2/eval_strat_gat.py для GATv2 на v2.3; v1 и v2.2 берутся из уже посчитанных предсказаний.
GATv2 + полносвязный, k=4: v1 (оригинальный чекпоинт 2026-04-15_gat_fc_last_k4) и v2 (этот эксперимент) на
стратифицированном test — та же метрика Curve и тот же набор, что у главы петель (2026-10-13_stratified_reeval).
Сравнение при равном числе увиденных событий: эпоха 700 у обоих (batch 128 → 17.9 млн событий, ~один проход);
у v1 дополнительно эпоха 1000 — его исходный финал (25.6 млн). Порядок хитов сверяется с _meta.npz v1.
"""
import glob, importlib.util, os, sys
import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

sys.path.insert(0, "/home/levos/experiments/2026-10-13_stratified_reeval")
from analyze_strat import Curve, TYPES, PRED as PRED_V1  # noqa: E402

HERE = "/home/levos/experiments/2026-10-20_features_v23"
OLD = "/home/levos/experiments/2026-04-15_gat_fc_last_k4"
torch.set_num_threads(10)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m


V1 = load("gat_v1", f"{OLD}/train_fc_last_k4.py")
V2 = load("gat_v23", f"{HERE}/train_gat_fc_last_k4_v23.py")
V22 = "/home/levos/experiments/2026-10-19_gat_fc_last_k4_v2"   # предсказания v1 и v2.2 уже посчитаны там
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
        m = mod.GATv2_FCLast(in_ch, 2).to(dev); m.load_state_dict(torch.load(ckpt, map_location=dev)); m.eval()
        probs, ys = [], []
        with torch.no_grad():
            for b in DataLoader(ev, batch_size=32, shuffle=False):
                b = feat(b.to(dev))
                probs.append(F.softmax(m(b.x, b.edge_index, b.batch), 1)[:, 1].cpu().numpy()); ys.append(b.y.cpu().numpy())
        assert np.array_equal(np.concatenate(ys).astype(np.int8), y), "порядок хитов не совпал"
        np.savez(path, p=np.concatenate(probs))
    p = np.load(path)["p"]
    r = [Curve(p[typ == k], y[typ == k], np.ones((typ == k).sum()), evi[typ == k]).p_at_r() for k in TYPES]
    print(f"  {name:22s} " + "  ".join(f"{v:.4f}" for v in r), flush=True)


print("P@R0.95, стратифицированный test:", " / ".join(TYPES.values()))
import shutil
for nm in ("v1_эпоха700", "v1_эпоха1000", "v2_эпоха700"):
    if not os.path.exists(f"{HERE}/preds_{nm}.npz"):
        shutil.copy(f"{V22}/preds_{nm}.npz", f"{HERE}/preds_{nm}.npz")
run(V1, None, 21, None, "v1_эпоха700")
run(V1, None, 21, None, "v1_эпоха1000")
run(V1, None, 21, None, "v2_эпоха700")
run(V2, lambda b: V2.add_features_v2(b), V2.F2.HIT_DIM, f"{HERE}/checkpoints/gat_fc_last_k4_v23_s0_700.pt", "v2.3_эпоха700")
