"""
Пункт 6 списка на перегон (PLAN §19): MPNN + мастер-вершина на всех слоях + признаки рёбер — на признаках v2.
Перенос 2026-06-29_mpnn_master_edge12_full_k4/train_mpnn_master_edge12.py (копия — orig_train_mpnn_master_edge12.py):
архитектура, оптимизатор, данные, batch — без изменений. Отличия: (1) признаки хитов и рёбер — v2
(2026-10-18_features_v2/features_v2.py, AUDIT_FEATURES.md), полный граф без петель i→i; (2) протокол главы петель —
1947 эпох (один проход по train), а не 2667; (3) зерно и тег — аргументами.
Слои 1–3: временной k=4 + звезда мастера; слой 4: полный граф хитов + звезда мастера.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import scatter
from torch_geometric.loader import DataLoader
import argparse
import os
import sys
import time
import glob
import random
import numpy as np
from sklearn.metrics import precision_score, recall_score, precision_recall_curve

DATA_DIR = "/home/levos/experiments/data_processed_50k"
PROJECT_DIR = "/home/levos/experiments/2026-10-19_mpnn_master_edge12_v2"
BATCH_SIZE = 48  # FC+edge+master star: similar memory to edge_geom; raise on 24GB if stable
NUM_WORKERS = 4
TOTAL_EPOCHS = 1947   # один проход по train — протокол главы петель (в оригинале 2667)
VIRTUAL_EPOCH_SIZE = 200
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

sys.path.insert(0, "/home/levos/experiments/2026-10-18_features_v2")
import features_v2 as F2  # noqa: E402
ST = {k: (v.to(DEVICE) if torch.is_tensor(v) else v)
      for k, v in torch.load("/home/levos/experiments/tools/feat_stats_v2.pt", weights_only=False).items()}
EDGE_DIM = F2.EDGE_DIM


def add_features_v2(batch):
    return F2.add_features_v2(batch, ST)


def edge_attr(x_full, edge_index):
    """Признаки рёбер v2, нормированные; x_full — хиты и мастер-вершины (мастер — центроид)."""
    return (F2.edge_attr_v2(x_full[:, :5], edge_index) - ST["edge_means"]) / (ST["edge_stds"] + 1e-8)


def append_master_vertex(batch):
    x = batch.x
    b_idx = batch.batch
    ei = batch.edge_index
    device = x.device
    num_real = x.size(0)
    master_x = scatter(x, b_idx, dim=0, reduce="mean")
    x_full = torch.cat([x, master_x], dim=0)
    m_global = num_real + b_idx
    hits = torch.arange(num_real, device=device)
    ei_master = torch.stack(
        [torch.cat([hits, m_global]), torch.cat([m_global, hits])],
        dim=0,
    )
    edge_index_full = torch.cat([ei, ei_master], dim=1)
    return x_full, edge_index_full, b_idx, num_real


class GeneralMPNNConvEdge(MessagePassing):
    def __init__(self, in_channels, out_channels, edge_dim: int = EDGE_DIM):
        super().__init__(aggr="mean")
        hidden = max(in_channels, out_channels) * 2
        in_f = 2 * in_channels + edge_dim
        self.f = nn.Sequential(
            nn.Linear(in_f, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, out_channels),
            nn.LayerNorm(out_channels),
            nn.GELU(),
        )
        self.u = nn.Sequential(
            nn.Linear(in_channels + out_channels, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, out_channels),
            nn.LayerNorm(out_channels),
        )

    def forward(self, x, edge_index, edge_attr):
        return self.propagate(edge_index, x=x, edge_attr=edge_attr)

    def message(self, x_i, x_j, edge_attr):
        return self.f(torch.cat([x_i, x_j, edge_attr], dim=-1))

    def update(self, aggr_out, x):
        return self.u(torch.cat([x, aggr_out], dim=-1))


class MPNN_MasterVertexEdge_AllLayers(nn.Module):
    """Master participates in layer 4 via FC hit graph + star edges; logits only for hits."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        ed = EDGE_DIM
        self.convs = nn.ModuleList()
        self.projs = nn.ModuleList()
        self.convs.append(GeneralMPNNConvEdge(in_channels, 256, ed))
        self.projs.append(nn.Linear(in_channels, 256))
        for _ in range(2):
            self.convs.append(GeneralMPNNConvEdge(256, 256, ed))
            self.projs.append(nn.Identity())
        self.fc_conv = GeneralMPNNConvEdge(256, 256, ed)
        self.head = nn.Sequential(
            nn.Linear(256, 512),
            nn.GELU(),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Linear(256, out_channels),
        )

    def forward(self, x_full, edge_index_pre_fc, batch_hits, num_real):
        h = x_full
        for i in range(3):
            ea = edge_attr(x_full, edge_index_pre_fc)
            h = F.gelu(self.convs[i](h, edge_index_pre_fc, ea) + self.projs[i](h))
        fc_ei = F2.fc_edge_index_no_self(batch_hits, num_real)
        ea_fc = edge_attr(x_full, fc_ei)
        h = F.gelu(self.fc_conv(h, fc_ei, ea_fc) + h)
        return self.head(h[:num_real])


class MediumDataset(torch.utils.data.IterableDataset):
    def __init__(self, split="train", k=4):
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
                                mask = (np.abs(indices[:, None] - indices) <= self.k) & (
                                    indices[:, None] != indices
                                )
                                data.edge_index = torch.from_numpy(np.array(np.where(mask))).long()
                            yield data
                    except GeneratorExit:
                        return
                    except Exception:
                        continue
        except GeneratorExit:
            return


def calculate_metrics(labels, probs):
    p, r, _ = precision_recall_curve(labels, probs)
    p_at_r095 = np.interp(0.95, r[::-1], p[::-1])
    preds = (probs > 0.5).astype(int)
    prec = precision_score(labels, preds, zero_division=0)
    rec = recall_score(labels, preds, zero_division=0)
    return prec, rec, p_at_r095


def evaluate(model, loader, num_batches=50):
    model.eval()
    all_labels, all_probs, losses = [], [], []
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if i >= num_batches:
                break
            batch = add_features_v2(batch.to(DEVICE))
            x_f, ei_f, b_h, n_r = append_master_vertex(batch)
            out = model(x_f, ei_f, b_h, n_r)
            losses.append(F.cross_entropy(out, batch.y).item())
            all_probs.extend(F.softmax(out, dim=1)[:, 1].cpu().numpy())
            all_labels.extend(batch.y.cpu().numpy())
    return np.mean(losses), *calculate_metrics(np.array(all_labels), np.array(all_probs))


def train(tag, seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    print(
        f"MPNN master+edge v2, master on ALL layers (FC+star), k=4 | {DEVICE} | batch={BATCH_SIZE} | seed={seed}"
    )
    model = MPNN_MasterVertexEdge_AllLayers(F2.HIT_DIM, 2).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    train_loader = DataLoader(
        MediumDataset("train", k=4), batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, pin_memory=True
    )
    val_loader = DataLoader(
        MediumDataset("val", k=4), batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, pin_memory=True
    )
    os.makedirs(f"{PROJECT_DIR}/checkpoints", exist_ok=True)
    log_file = os.path.join(PROJECT_DIR, f"train_{tag}.log")
    n_par = sum(p.numel() for p in model.parameters())
    with open(log_file, "w") as f:
        f.write(f"# mpnn_master_edge12 feat=v2 batch={BATCH_SIZE} epochs={TOTAL_EPOCHS} lr=1e-4 params={n_par} seed={seed}\n")
        f.write(
            "Epoch | Time_Start | Duration | LR | T_Loss | T_Prec | T_Rec | T_P@R0.95 | V_Loss | V_Prec | V_Rec | V_P@R0.95\n"
        )

    epoch = 1
    start_time = time.time()
    t_labels, t_probs, t_losses = [], [], []
    model.train()
    for i, batch in enumerate(train_loader):
        batch = add_features_v2(batch.to(DEVICE, non_blocking=True))
        x_f, ei_f, b_h, n_r = append_master_vertex(batch)
        optimizer.zero_grad(set_to_none=True)
        out = model(x_f, ei_f, b_h, n_r)
        loss = F.cross_entropy(out, batch.y)
        loss.backward()
        optimizer.step()
        t_losses.append(loss.item())
        t_probs.extend(F.softmax(out, dim=1)[:, 1].detach().cpu().numpy())
        t_labels.extend(batch.y.cpu().numpy())

        if (i + 1) % VIRTUAL_EPOCH_SIZE == 0:
            duration = time.time() - start_time
            start_clock = time.strftime("%H:%M:%S", time.localtime(start_time))
            t_loss, t_prec, t_rec, t_p95 = np.mean(t_losses), *calculate_metrics(
                np.array(t_labels), np.array(t_probs)
            )
            v_loss, v_prec, v_rec, v_p95 = evaluate(model, val_loader)
            log_str = (
                f"{epoch:04d} | {start_clock} | {duration:5.1f}s | 1.0e-04 | {t_loss:.4f} | {t_prec:.4f} | "
                f"{t_rec:.4f} | {t_p95:.4f} | {v_loss:.4f} | {v_prec:.4f} | {v_rec:.4f} | {v_p95:.4f}"
            )
            print(log_str)
            with open(log_file, "a") as f:
                f.write(log_str + "\n")
            if epoch % 100 == 0:
                torch.save(
                    model.state_dict(),
                    f"{PROJECT_DIR}/checkpoints/{tag}_{epoch}.pt",
                )
            epoch += 1
            if epoch > TOTAL_EPOCHS:
                break
            t_labels, t_probs, t_losses = [], [], []
            start_time = time.time()
            model.train()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="mpnn_master_edge12_v2_s0")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    train(a.tag, a.seed)
