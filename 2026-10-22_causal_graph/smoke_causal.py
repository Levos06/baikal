"""Проверки перед прогоном: (1) с --causal none скрипт считает побитно то же, что исходный train_direction.py;
(2) с --causal nhat при нулевом старте выход совпадает с none; (3) причинный граф строится и у него разумная
плотность, а на истинном направлении он связывает сигнальные хиты."""
import sys, torch, numpy as np, torch.nn.functional as F
sys.path.insert(0, "/home/levos/experiments/2026-10-22_causal_graph")
sys.path.insert(0, "/home/levos/experiments/2026-10-21_soft_filter_direction")
import train_dir_causal as T
import importlib.util
spec = importlib.util.spec_from_file_location("orig", "/home/levos/experiments/2026-10-21_soft_filter_direction/train_direction.py")
O = importlib.util.module_from_spec(spec); sys.modules["orig"] = O; spec.loader.exec_module(O)
dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0)
st = torch.load(T.STATS_PATH, weights_only=True); means, stds = st["means"].to(dev), st["stds"].to(dev)
ev = torch.load(sorted(__import__("glob").glob(f"{T.DATA_DIR}/val/*.pt"))[0], weights_only=False)[:16]
ev = [T.with_k_edges(e) for e in ev]
from torch_geometric.loader import DataLoader
b = next(iter(DataLoader(ev, batch_size=8, shuffle=False)))
kw = dict(in_ch=25, aux_hit=True, nll=True, fc="last", phys_edges=True)
torch.manual_seed(1); m_o = O.DirLoopedMPNN(2, 3, **kw).to(dev).eval()
torch.manual_seed(1); m_n = T.DirLoopedMPNN(2, 3, causal="none", **kw).to(dev).eval()
torch.manual_seed(1); m_c = T.DirLoopedMPNN(2, 3, causal="nhat", **kw).to(dev).eval()
m_n.load_state_dict(m_o.state_dict())
sd = m_c.state_dict(); sd.update({k: v for k, v in m_o.state_dict().items() if k in sd}); m_c.load_state_dict(sd)
with torch.no_grad():
    _, r_o = O.run_batch(m_o, b.clone(), dev, means, stds, centered=True)
    _, r_n = T.run_batch(m_n, b.clone(), dev, means, stds, centered=True)
    _, r_c = T.run_batch(m_c, b.clone(), dev, means, stds, centered=True)
d1 = max(float((a - c).abs().max()) for a, c in zip(r_o[0], r_n[0]))
d2 = max(float((a - c).abs().max()) for a, c in zip(r_o[0], r_c[0]))
print(f"1) none против исходника: {d1:.3e}")
print(f"2) nhat при нулевом старте против исходника: {d2:.3e}")
# 3) плотность графа и доля сигнальных связей при ИСТИННОМ направлении
bb = T.add_centered(T.add_features_21_norm(b.clone().to(dev), means, stds))
x_f, ei_f, b_h, n_r = T.append_master_vertex(bb)
n_true = F.normalize(bb.n.view(-1, 3).to(dev), dim=1)
ei_c = T.causal_edge_index(x_f[:, 1:5].contiguous(), b_h, n_true, n_r)
y = bb.y.cpu().numpy(); i, j = ei_c[0].cpu().numpy(), ei_c[1].cpu().numpy()
npair = sum(int((b_h[:n_r] == g).sum()) ** 2 - int((b_h[:n_r] == g).sum()) for g in range(int(b_h[:n_r].max()) + 1))
print(f"3) рёбер {ei_c.size(1)} из {npair} пар ({ei_c.size(1)/max(npair,1):.2f}); "
      f"доля связей сигнал-сигнал {np.mean(y[i]*y[j]):.3f} при доле сигнала {y.mean():.3f}; "
      f"сигнальные пары охвачены: {np.mean((y[i]*y[j])>0)/max(1e-9,np.mean(y)**2):.1f}× случайного")
