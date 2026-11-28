"""Проверка переключателя признаков (18.10).
Режим «out»: прогнать фиксированные батчи через сети v1 из кода в CODE_DIR и сохранить выходы — запускается дважды,
со старым и новым кодом, затем выходы сравниваются побитно. Режим «v2»: построить сети на признаках v2, сделать
шаги обучения на одном батче — потеря должна падать, всё конечное.
Запуск: python3 test_switch.py out CODE_DIR OUT.npz | python3 test_switch.py v2 CODE_DIR | python3 test_switch.py cmp A.npz B.npz
"""
import importlib.util
import sys

import numpy as np

mode = sys.argv[1]
if mode == "cmp":
    a, b = np.load(sys.argv[2]), np.load(sys.argv[3])
    for k in a.files:
        d = np.abs(a[k] - b[k]).max()
        print(f"  {k:22s} макс. расхождение {d:.3e} {'— побитно' if d == 0 else ''}")
    sys.exit()

code = sys.argv[2]
import torch  # noqa: E402
from torch_geometric.loader import DataLoader  # noqa: E402


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m


TL = load("train_loop", f"{code}/2026-09-22_mpnn_loop_k4/train_loop.py")
TD = load("train_direction", f"{code}/2026-10-13_direction_k4/train_direction.py")
torch.manual_seed(0)
st = torch.load(TL.STATS_PATH, weights_only=True); means, stds = st["means"], st["stds"]
ev = torch.load(sorted(__import__("glob").glob(f"{TD.DATA_DIR}/val/*.pt"))[0], weights_only=False)[:64]
ev = [TD.with_k_edges(e) for e in ev]
batches = list(DataLoader(ev, batch_size=32))

if mode == "out":
    out = {}
    with torch.no_grad():
        sn = TD.load_signal_noise("fclast_L2_N3", "cpu")
        for i, b in enumerate(batches):
            g = TL.add_features_21_norm(b.clone(), means, stds)
            x_f, ei, bh, nr = TL.append_master_vertex(g)
            out[f"sn_{i}"] = sn(x_f, ei, nr, return_all=True, batch_hits=bh)[-1].numpy()
        m = TD.DirLoopedMPNN(2, 3, in_ch=25, aux_hit=True, nll=True, fc="last", phys_edges=True)
        m.load_state_dict(torch.load(f"{code}/2026-10-13_direction_k4/checkpoints/best_dir_combo_loop_s0.pt"
                                     if False else "/home/levos/experiments/2026-10-13_direction_k4/checkpoints/best_dir_combo_loop_s0.pt",
                                     map_location="cpu"))
        m.eval()
        for i, b in enumerate(batches):
            fb, _ = TD.filter_batch(sn, b.clone(), "cpu", means, stds, 0.5)
            bb, res = TD.run_batch(m, fb, "cpu", means, stds, centered=True)
            out[f"dir_{i}"] = res[0][-1].numpy(); out[f"dir_hit_{i}"] = res[1][-1].numpy()
    np.savez(sys.argv[3], **out)
    print("сохранено", list(out))
elif mode == "v2":
    import torch.nn.functional as F
    TL.set_feat("v2")
    print(f"v2: вход хита {TL.in_dim()}, ребро {TL.edge_dim()}")
    for name, kw in (("сигнал/шум L2×N3+FC", dict(layers=2, loops=3, fc="last")),
                     ("сигнал/шум L6 послед.", dict(layers=6, loops=1, fc_period=2))):
        torch.manual_seed(0)
        m = TL.LoopedMPNN(TL.in_dim(), 2, **kw); opt = torch.optim.Adam(m.parameters(), lr=1e-3)
        b = TL.featurize(batches[0].clone(), means, stds)
        assert torch.isfinite(b.x).all()
        x_f, ei, bh, nr = TL.append_master_vertex(b)
        L = []
        for _ in range(30):
            opt.zero_grad(); outs = m(x_f, ei, nr, return_all=True, batch_hits=bh)
            loss = torch.stack([F.cross_entropy(o, b.y) for o in outs]).mean(); loss.backward(); opt.step(); L.append(loss.item())
        print(f"  {name}: потеря {L[0]:.3f} → {L[-1]:.3f}, параметров {sum(p.numel() for p in m.parameters())}")
    torch.manual_seed(0)
    m = TD.DirLoopedMPNN(2, 3, in_ch=TL.in_dim(), aux_hit=True, nll=True, fc="last"); opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    b = batches[0].clone()
    L = []
    for _ in range(30):
        opt.zero_grad(); bb, (outs, hits) = TD.run_batch(m, b.clone(), "cpu", means, stds)
        loss = torch.stack([TD.angle_rad(o[:, :3], bb.n).mean() for o in outs]).mean() + \
               torch.stack([F.cross_entropy(h, bb.y) for h in hits]).mean()
        loss.backward(); opt.step(); L.append(loss.item())
    print(f"  направление L2×N3 (σ, aux): потеря {L[0]:.3f} → {L[-1]:.3f}")
    # старт направления v2 с сети сигнал/шум v2: веса совпадают по форме без дополнения нулями
    sn = TL.LoopedMPNN(TL.in_dim(), 2, layers=2, loops=3, fc="last")
    st_ = TD.init_state(m, sn.state_dict())
    print("  init_state v2: ключей из сети сигнал/шум перенесено", sum(1 for k in sn.state_dict() if not k.startswith("head.")))
