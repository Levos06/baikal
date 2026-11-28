"""Проверки перед прогоном: (1) с --r0-weight 0 выход совпадает с исходным скриптом; (2) метки точки
подхватываются по eid и расстояние между прямыми при истинных параметрах близко к нулю; (3) шаг обучения
с ненулевым весом проходит."""
import importlib.util, sys, glob, torch, numpy as np
sys.path.insert(0, "/home/levos/experiments/2026-10-24_r0_loss")
sys.path.insert(0, "/home/levos/experiments/2026-10-21_soft_filter_direction")
import train_dir_r0 as T
spec = importlib.util.spec_from_file_location("orig", "/home/levos/experiments/2026-10-21_soft_filter_direction/train_direction.py")
O = importlib.util.module_from_spec(spec); sys.modules["orig"] = O; spec.loader.exec_module(O)
dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# 1) тождественность при выключенном втором члене
st = torch.load(T.STATS_PATH, weights_only=True); means, stds = st["means"].to(dev), st["stds"].to(dev)
ev = [T.with_k_edges(e) for e in torch.load(sorted(glob.glob(f"{T.DATA_DIR}/val/*.pt"))[0], weights_only=False)[:16]]
from torch_geometric.loader import DataLoader
b = next(iter(DataLoader(ev, batch_size=8, shuffle=False)))
kw = dict(in_ch=25, aux_hit=True, nll=True, fc="last", phys_edges=True)
torch.manual_seed(1); m_o = O.DirLoopedMPNN(2, 3, **kw).to(dev).eval()
torch.manual_seed(1); m_n = T.DirLoopedMPNN(2, 3, predict_r0=False, **kw).to(dev).eval()
m_n.load_state_dict(m_o.state_dict())
with torch.no_grad():
    _, r_o = O.run_batch(m_o, b.clone(), dev, means, stds, centered=True)
    _, r_n = T.run_batch(m_n, b.clone(), dev, means, stds, centered=True)
print(f"1) с выключенным членом против исходника: {max(float((a-c).abs().max()) for a,c in zip(r_o[0], r_n[0])):.3e}")

# 2) метки и расстояние при истинных параметрах
tab = T.load_r0("val")
eid = b.eid.cpu(); tgt = tab[eid]
ok = ~torch.isnan(tgt[:, 0])
n_true = b.n.double()
d = T.line_distance(tgt[ok].double(), n_true[ok], tgt[ok].double(), n_true[ok])
print(f"2) меток подхвачено {int(ok.sum())}/{len(ok)}; расстояние прямой до себя: макс {float(d.max()):.2e} м")
shift = tgt[ok].double() + torch.tensor([10.0, 0, 0]).double()      # сдвиг на 10 м поперёк
d2 = T.line_distance(shift, n_true[ok], tgt[ok].double(), n_true[ok])
print(f"   после сдвига точки на 10 м: медиана расстояния {float(d2.median()):.2f} м (ожидается ~10 м или меньше)")

# 3) шаг обучения с ненулевым весом
torch.manual_seed(1); m_r = T.DirLoopedMPNN(2, 3, predict_r0=True, **kw).to(dev)
bb, res = T.run_batch(m_r, b.clone(), dev, means, stds, centered=True)
outs = res[0] if isinstance(res, tuple) else res
import torch.nn.functional as F
nd = F.normalize(outs[-1][:, :3], dim=1); raw = outs[-1][:, -3:] * T.R0_SCALE
p = raw - (raw * nd).sum(1, keepdim=True) * nd
dd = T.line_distance(p[ok].double(), nd[ok].double(), tgt[ok].to(dev).double(), bb.n[ok].double())
print(f"3) выход головы: {outs[-1].shape[1]} чисел; расстояние до истинной прямой у необученной сети: "
      f"медиана {float(dd.median()):.0f} м")
(dd.mean() / T.R0_SCALE).backward()
print("   градиент прошёл:", all(p.grad is not None for n, p in m_r.named_parameters() if p.requires_grad and "head" in n))
