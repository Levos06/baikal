"""
Разброс зёрен GATv2 (2026-10-21_gat_seed_spread): копия 2026-10-20_features_v23/train_gat_fc_last_k4_v23.py, отличие — папка.
Проверка признаков v2.3 (NOTES.md, критерий 2) на GATv2 — копия 2026-10-19_gat_fc_last_k4_v2/train_gat_fc_last_k4_v2.py, где
меняется только модуль признаков (features_v23) и статистики (feat_stats_v23.pt). Исходное описание: GATv2, 3 локальных слоя (k=4) + последний слой по полному графу — на признаках v2.
Перенос 2026-04-15_gat_fc_last_k4/train_fc_last_k4.py (копия — orig_train_fc_last_k4.py): архитектура, оптимизатор,
batch 128, данные — без изменений. Отличия: (1) признаки хитов — v2 (2026-10-18_features_v2/features_v2.py,
AUDIT_FEATURES.md); у GAT нет признаков рёбер, граф тот же; (2) длительность — один проход по train, как в главе петель:
18.7 млн событий / (128 × 200) ≈ 730 эпох (в оригинале 1000 эпох = 25.6 млн); (3) зерно и тег — аргументами.
"""
import torch
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv
from torch_geometric.utils import scatter
from torch_geometric.loader import DataLoader
import os
import time
import glob
import random
import numpy as np
import sys
import argparse
from sklearn.metrics import precision_score, recall_score, precision_recall_curve

# --- CONFIG ---
DATA_DIR = "/home/levos/experiments/data_processed_50k"
PROJECT_DIR = "/home/levos/experiments/2026-10-21_gat_seed_spread"
BATCH_SIZE = 128 # Lower batch size because FC layer is memory intensive
NUM_WORKERS = 4
TOTAL_EPOCHS = 730   # один проход по train при batch 128 (в оригинале 1000)
VIRTUAL_EPOCH_SIZE = 200
DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

sys.path.insert(0, "/home/levos/experiments/2026-10-20_features_v23")
import features_v23 as F2  # noqa: E402  (v2.3)
ST = {k: (v.to(DEVICE) if torch.is_tensor(v) else v)
      for k, v in torch.load("/home/levos/experiments/tools/feat_stats_v23.pt", weights_only=False).items()}


def add_features_v2(batch):
    return F2.add_features_v2(batch, ST)


def get_complete_edge_index(batch_vector):
    # Returns edge_index where nodes in same batch are fully connected
    device = batch_vector.device
    nodes_range = torch.arange(batch_vector.size(0), device=device)
    # This is memory intensive for very large batches, but okay for Baikal (avg ~50 nodes/event)
    row = nodes_range.repeat_interleave(nodes_range.size(0))
    col = nodes_range.repeat(nodes_range.size(0))
    mask = batch_vector[row] == batch_vector[col]
    # Optionally remove self-loops: mask &= (row != col)
    return torch.stack([row[mask], col[mask]], dim=0)

class GATv2_FCLast(torch.nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.convs = torch.nn.ModuleList()
        self.projs = torch.nn.ModuleList()
        
        # Layers 1-3: Standard GATv2 (Local Connectivity)
        self.convs.append(GATv2Conv(in_channels, 64, heads=4))
        self.projs.append(torch.nn.Linear(in_channels, 256))
        
        for _ in range(2):
            self.convs.append(GATv2Conv(256, 64, heads=4))
            self.projs.append(torch.nn.Identity())
            
        # Layer 4: GATv2 with Complete Graph (Global Connectivity)
        self.fc_conv = GATv2Conv(256, 64, heads=4)
        
        self.head = torch.nn.Sequential(
            torch.nn.Linear(256, 512), torch.nn.GELU(),
            torch.nn.Linear(512, 256), torch.nn.GELU(),
            torch.nn.Linear(256, out_channels)
        )
        
    def forward(self, x, edge_index, batch_vector):
        h = x
        # First 3 layers (Local)
        for i in range(3):
            h = F.gelu(self.convs[i](h, edge_index) + self.projs[i](h))
        
        # Last layer (Global / Fully Connected)
        fc_edge_index = get_complete_edge_index(batch_vector)
        h = F.gelu(self.fc_conv(h, fc_edge_index) + h) # Residual skip
        
        return self.head(h)

class MediumDataset(torch.utils.data.IterableDataset):
    def __init__(self, split='train', k=4):
        super().__init__()
        self.data_dir = os.path.join(DATA_DIR, split)
        self.k = k
    def __iter__(self):
        try:
            while True:
                files = sorted(glob.glob(os.path.join(self.data_dir, "*.pt")))
                random.shuffle(files)
                for f in files:
                    try:
                        data_list = torch.load(f, weights_only=False)
                        random.shuffle(data_list)
                        for data in data_list:
                            num_nodes = data.x.size(0)
                            if num_nodes <= 1:
                                data.edge_index = torch.zeros((2, 0), dtype=torch.long)
                            else:
                                indices = np.arange(num_nodes)
                                mask = (np.abs(indices[:, None] - indices) <= self.k) & (indices[:, None] != indices)
                                data.edge_index = torch.from_numpy(np.array(np.where(mask))).long()
                            yield data
                    except GeneratorExit: return
                    except: continue
        except GeneratorExit: return

def calculate_metrics(labels, probs):
    p, r, _ = precision_recall_curve(labels, probs)
    p_at_r09 = np.interp(0.9, r[::-1], p[::-1])
    preds = (probs > 0.5).astype(int)
    prec = precision_score(labels, preds, zero_division=0); rec = recall_score(labels, preds, zero_division=0)
    return prec, rec, p_at_r09

def evaluate(model, loader, num_batches=50):
    model.eval()
    all_labels, all_probs, losses = [], [], []
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if i >= num_batches: break
            batch = add_features_v2(batch.to(DEVICE))
            out = model(batch.x, batch.edge_index, batch.batch)
            losses.append(F.cross_entropy(out, batch.y).item())
            all_probs.extend(F.softmax(out, dim=1)[:, 1].cpu().numpy()); all_labels.extend(batch.y.cpu().numpy())
    return np.mean(losses), *calculate_metrics(np.array(all_labels), np.array(all_probs))

def train(tag, seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    print(f"GATv2 FC-last k=4,  признаки v2.3 | {DEVICE} | seed={seed}")
    model = GATv2_FCLast(F2.HIT_DIM, 2).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    train_loader = DataLoader(MediumDataset('train', k=4), batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(MediumDataset('val', k=4), batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, pin_memory=True)
    
    os.makedirs(f"{PROJECT_DIR}/checkpoints", exist_ok=True)
    log_file = os.path.join(PROJECT_DIR, f"train_{tag}.log")
    n_par = sum(p.numel() for p in model.parameters())
    with open(log_file, "w") as f:
        f.write(f"# gat_fc_last_k4 feat=v2.3 batch={BATCH_SIZE} epochs={TOTAL_EPOCHS} lr=1e-4 params={n_par} seed={seed}\n")
        f.write("Epoch | Time_Start | Duration | LR | T_Loss | T_Prec | T_Rec | T_P@R0.9 | V_Loss | V_Prec | V_Rec | V_P@R0.9\n")
    
    epoch = 1
    start_time = time.time()
    t_labels, t_probs, t_losses = [], [], []
    
    model.train()
    for i, batch in enumerate(train_loader):
        batch = add_features_v2(batch.to(DEVICE, non_blocking=True))
        optimizer.zero_grad(set_to_none=True)
        out = model(batch.x, batch.edge_index, batch.batch)
        loss = F.cross_entropy(out, batch.y); loss.backward(); optimizer.step()
        
        t_losses.append(loss.item()); t_probs.extend(F.softmax(out, dim=1)[:, 1].detach().cpu().numpy()); t_labels.extend(batch.y.cpu().numpy())
        
        if (i + 1) % VIRTUAL_EPOCH_SIZE == 0:
            duration = time.time() - start_time; start_clock = time.strftime("%H:%M:%S", time.localtime(start_time))
            t_loss, t_prec, t_rec, t_p9 = np.mean(t_losses), *calculate_metrics(np.array(t_labels), np.array(t_probs))
            v_loss, v_prec, v_rec, v_p9 = evaluate(model, val_loader)
            log_str = f"{epoch:04d} | {start_clock} | {duration:5.1f}s | 1.0e-04 | {t_loss:.4f} | {t_prec:.4f} | {t_rec:.4f} | {t_p9:.4f} | {v_loss:.4f} | {v_prec:.4f} | {v_rec:.4f} | {v_p9:.4f}"
            print(log_str)
            with open(log_file, "a") as f: f.write(log_str + "\n")
            if epoch % 100 == 0: torch.save(model.state_dict(), f"{PROJECT_DIR}/checkpoints/{tag}_{epoch}.pt")
            epoch += 1
            if epoch > TOTAL_EPOCHS: break
            t_labels, t_probs, t_losses = [], [], []; start_time = time.time(); model.train()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="gat_fc_last_k4_v23_s0")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    train(a.tag, a.seed)
