"""Дымовая проверка переноса: сеть строится, признаки конечны, потеря на одном батче падает."""
import glob, importlib.util, sys
import torch, torch.nn.functional as F
from torch_geometric.loader import DataLoader
spec = importlib.util.spec_from_file_location("m", sys.argv[1]); M = importlib.util.module_from_spec(spec); sys.modules["m"] = M; spec.loader.exec_module(M)
torch.manual_seed(0)
it = iter(DataLoader(M.MediumDataset("val", k=4), batch_size=32, num_workers=0))
b = M.add_features_v2(next(it).to(M.DEVICE)); assert torch.isfinite(b.x).all()
x_f, ei, bh, nr = M.append_master_vertex(b)
m = M.MPNN_MasterVertexEdge_AllLayers(M.F2.HIT_DIM, 2).to(M.DEVICE); opt = torch.optim.Adam(m.parameters(), lr=1e-4)
L = []
for _ in range(30):
    opt.zero_grad(); loss = F.cross_entropy(m(x_f, ei, bh, nr), b.y); loss.backward(); opt.step(); L.append(loss.item())
print(f"параметров {sum(p.numel() for p in m.parameters())}, потеря {L[0]:.3f} → {L[-1]:.3f}")
