"""
База сигнал/шум на признаках v2.3 — шаг 3 проверки v2.3 (2026-10-20_features_v23/NOTES.md, решение Льва 21.10:
один прогон базы; если выйдет за разброс зёрен v2.2 вверх — перегонять остальное). Копия 2026-10-19_sn_v2_base/train_sn_v2.py,
отличие — модуль и статистики признаков. Исходное описание: база сигнал/шум на признаках v2.

Тот же код обучения, что у главы петель (2026-09-22_mpnn_loop_k4/train_loop.py): петля L×N с мастер-вершиной,
временной граф k=4, полносвязный слой, потеря после каждого прохода. Отличие одно — входные признаки:
v2 из 2026-10-18_features_v2/features_v2.py (физические единицы, опора — хит с наибольшим зарядом, полный граф
без петель i→i, нормировка по смеси train). Разбор, почему v1 сломаны, — AUDIT_FEATURES.md.

  база:          --layers 2 --loops 3 --fc last
  последовательная (контроль): --layers 6 --loops 1 --fc none --fc-period 2
"""
import argparse
import glob
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from sklearn.metrics import precision_recall_curve, precision_score, recall_score
from torch_geometric.loader import DataLoader
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import scatter

DATA_DIR = "/home/levos/experiments/data_processed_50k"
HIDDEN = 256

sys.path.insert(0, "/home/levos/experiments/2026-10-20_features_v23")
import features_v23 as F2  # noqa: E402  (v2.3)
FEAT_STATS = "/home/levos/experiments/tools/feat_stats_v23.pt"
_ST = torch.load(FEAT_STATS, weights_only=False)
IN_DIM, EDGE_DIM = F2.HIT_DIM, F2.EDGE_DIM


def featurize(batch):
    """Признаки хитов v2 (5 сырых, q → log q, + производные), нормированные по статистикам v2."""
    st = {k: (v.to(batch.x.device) if torch.is_tensor(v) else v) for k, v in _ST.items()}
    return F2.add_features_v2(batch, st)


def edge_feats(x_full, edge_index):
    """Признаки рёбер v2 по x_full (хиты + мастер-вершины; мастер — центроид)."""
    m, s = _ST["edge_means"].to(x_full.device), _ST["edge_stds"].to(x_full.device)
    return (F2.edge_attr_v2(x_full[:, :5], edge_index) - m) / (s + 1e-8)


# --------------------------------------------------------------------------- данные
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
                            n = data.x.size(0)
                            if n <= 1:
                                data.edge_index = torch.zeros((2, 0), dtype=torch.long)
                            else:
                                idx = np.arange(n)
                                mask = (np.abs(idx[:, None] - idx) <= self.k) & (idx[:, None] != idx)
                                data.edge_index = torch.from_numpy(np.array(np.where(mask))).long()
                            yield data
                    except GeneratorExit:
                        return
                    except Exception:
                        continue
        except GeneratorExit:
            return


# --------------------------------------------------------------------------- граф
def append_master_vertex(batch):
    x, b_idx, ei = batch.x, batch.batch, batch.edge_index
    num_real = x.size(0)
    master_x = scatter(x, b_idx, dim=0, reduce="mean")
    x_full = torch.cat([x, master_x], dim=0)
    m_global = num_real + b_idx
    hits = torch.arange(num_real, device=x.device)
    ei_master = torch.stack(
        [torch.cat([hits, m_global]), torch.cat([m_global, hits])], dim=0
    )
    return x_full, torch.cat([ei, ei_master], dim=1), b_idx, num_real


# --------------------------------------------------------------------------- модель
class GeneralMPNNConvEdge(MessagePassing):
    def __init__(self, in_channels, out_channels, edge_dim=EDGE_DIM):
        super().__init__(aggr="mean")
        hidden = max(in_channels, out_channels) * 2
        self.f = nn.Sequential(
            nn.Linear(2 * in_channels + edge_dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, out_channels), nn.LayerNorm(out_channels), nn.GELU(),
        )
        self.u = nn.Sequential(
            nn.Linear(in_channels + out_channels, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, out_channels), nn.LayerNorm(out_channels),
        )

    def forward(self, x, edge_index, edge_attr):
        return self.propagate(edge_index, x=x, edge_attr=edge_attr)

    def message(self, x_i, x_j, edge_attr):
        return self.f(torch.cat([x_i, x_j, edge_attr], dim=-1))

    def update(self, aggr_out, x):
        return self.u(torch.cat([x, aggr_out], dim=-1))


class LoopedMPNN(nn.Module):
    """Ядро из `layers` слоёв, прогоняемое `loops` раз с общими весами.

    loops=1 — обычная последовательная сеть (контроль).
    Голова общая для всех итераций: каждая итерация обязана сама давать предсказание.
    """

    def __init__(self, in_channels, out_channels, layers=2, loops=3, grad_ckpt=False,
                 feedback="none", fc="none", fc_period=0, keep_input=False):
        super().__init__()
        # keep_input: последние in_channels каналов состояния отданы под исходные
        # признаки и переписываются ими перед каждым проходом. Мотивация Ивана Вячеславовича:
        # после 4-6 итераций сеть может «забыть», что было на входе (over-squashing).
        self.keep_input = keep_input
        self.in_ch = in_channels
        self.fc = fc  # none | tail | last
        # fc_period=K: каждый K-й слой ядра идёт по полному графу.
        # При K=L это то же, что fc="last"; при N=1 даёт контроль без петель
        # с тем же числом полносвязных применений, но своими весами у каждого слоя.
        self.fc_period = fc_period
        self.loops = loops
        self.grad_ckpt = grad_ckpt
        self.feedback = feedback  # none | soft | softc | gate | hard
        enc_in = in_channels + (1 if feedback == "hard" else 0)
        enc_out = HIDDEN - in_channels if keep_input else HIDDEN
        self.enc = nn.Sequential(nn.Linear(enc_in, enc_out), nn.LayerNorm(enc_out), nn.GELU())
        # мягкая обратная связь: текущее мнение о хите подмешивается в его состояние.
        # bias=False: сдвиг задаётся только мнением, своего смещения у связи нет.
        # soft  — мнение как есть, p из [0, 1]: «уверенный шум» не двигает состояние никуда.
        # softc — мнение по шкале [-1, 1]: «уверенный шум» двигает в сторону, противоположную
        #         «уверенному сигналу». Так просил Иван Вячеславович (встреча 09.10).
        # gate  — то же мнение, но множителем: h *= 1 + v*(2p-1). При p=0.5 («мнения нет»)
        #         множитель равен единице и состояние не трогается.
        self.fb = (nn.Linear(1, HIDDEN, bias=False)
                   if feedback in ("soft", "softc", "gate") else None)
        self.core = nn.ModuleList(
            [GeneralMPNNConvEdge(HIDDEN, HIDDEN, EDGE_DIM) for _ in range(layers)]
        )
        # "tail" — ОДИН лишний слой после всей петли (параметров больше на один слой)
        # "last" — последний слой ядра работает на полном графе ВМЕСТО временного
        #          (параметров столько же, но O(n^2) рёбер на каждом проходе)
        self.fc_conv = GeneralMPNNConvEdge(HIDDEN, HIDDEN, EDGE_DIM) if fc == "tail" else None
        self.head = nn.Sequential(
            nn.Linear(HIDDEN, 512), nn.GELU(),
            nn.Linear(512, 256), nn.GELU(),
            nn.Linear(256, out_channels),
        )

    def _one_pass(self, h, edge_index, ea, ei_fc=None, ea_fc=None):
        last = len(self.core) - 1
        for i, conv in enumerate(self.core):
            is_fc = (i == last and self.fc == "last") or \
                    (self.fc_period > 0 and (i + 1) % self.fc_period == 0)
            if is_fc:
                h = F.gelu(conv(h, ei_fc, ea_fc) + h)
            else:
                h = F.gelu(conv(h, edge_index, ea) + h)
        return h

    def forward(self, x_full, edge_index, num_real, return_all=False, batch_hits=None):
        ea = edge_feats(x_full, edge_index)
        n_tot = x_full.size(0)
        ei_fc = ea_fc = None
        if self.fc != "none" or self.fc_period > 0:
            if batch_hits is None:
                raise ValueError("для полносвязного слоя нужен batch_hits")
            # полный граф и его признаки по проходам не меняются — считаем один раз
            ei_fc = F2.fc_edge_index_no_self(batch_hits, num_real)
            ea_fc = edge_feats(x_full, ei_fc)
        if self.feedback == "hard":
            # мнения ещё нет: ставим середину шкалы. Ноль здесь читался бы сетью как
            # уверенное «всё шум», потому что энкодер общий для всех проходов.
            p = x_full.new_full((n_tot, 1), 0.5)
            h = self.enc(torch.cat([x_full, p], dim=1))
        else:
            h = self.enc(x_full)
        raw = x_full[:, :self.in_ch]
        if self.keep_input:
            h = torch.cat([h, raw], dim=1)
        outs = []
        for it in range(self.loops):
            if self.grad_ckpt and self.training:
                # активации прохода не хранятся, а пересчитываются на обратном ходе:
                # память ~ один проход вместо N, ценой лишнего прямого прохода
                h = checkpoint(self._one_pass, h, edge_index, ea, ei_fc, ea_fc,
                               use_reentrant=False)
            else:
                h = self._one_pass(h, edge_index, ea, ei_fc, ea_fc)
            if self.keep_input:
                h = torch.cat([h[:, :HIDDEN - self.in_ch], raw], dim=1)
            logits = self.head(h[:num_real])
            if return_all:
                outs.append(logits)
            if self.feedback != "none" and it < self.loops - 1:
                # мнение о хите: вероятность того, что он сигнальный.
                # Мастеру события даётся среднее ПО ЕГО СОБЫТИЮ: общий средний по батчу
                # перетекал бы между независимыми событиями и разошёлся бы с инференсом.
                p_hits = F.softmax(logits, dim=1)[:, 1:2]
                if batch_hits is None:
                    raise ValueError("для обратной связи нужен batch_hits — индекс события у хита")
                p_master = scatter(p_hits, batch_hits, dim=0,
                                   dim_size=n_tot - num_real, reduce="mean")
                p = torch.cat([p_hits, p_master], dim=0)
                if self.feedback == "soft":
                    h = h + self.fb(p)               # состояние переносится, мнение домешано
                elif self.feedback == "softc":
                    h = h + self.fb(2.0 * p - 1.0)   # то же, но мнение отцентрировано
                elif self.feedback == "gate":
                    h = h * (1.0 + self.fb(2.0 * p - 1.0))   # мнение как множитель
                else:
                    h = self.enc(torch.cat([x_full, p], dim=1))  # состояние сбрасывается
        if self.fc_conv is not None:
            h = F.gelu(self.fc_conv(h, ei_fc, ea_fc) + h)
            logits = self.head(h[:num_real])
            if return_all:
                outs.append(logits)          # последний выход — уже после полносвязного слоя
            else:
                return logits
        if return_all:
            return outs
        return self.head(h[:num_real])


# --------------------------------------------------------------------------- метрики
def calculate_metrics(labels, probs):
    p, r, _ = precision_recall_curve(labels, probs)
    p_at_r095 = np.interp(0.95, r[::-1], p[::-1])
    preds = (probs > 0.5).astype(int)
    return precision_score(labels, preds, zero_division=0), recall_score(labels, preds, zero_division=0), p_at_r095


def evaluate(model, loader, device, num_batches=50, per_iter=False):
    """Метрики по последней итерации; при per_iter — ещё и P@R0.95 на каждой итерации."""
    model.eval()
    all_labels, all_probs, losses = [], [], []
    per_iter_probs = None
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if i >= num_batches:
                break
            batch = featurize(batch.to(device))
            x_f, ei_f, b_h, n_r = append_master_vertex(batch)
            outs = model(x_f, ei_f, n_r, return_all=True, batch_hits=b_h)
            losses.append(F.cross_entropy(outs[-1], batch.y).item())
            all_probs.extend(F.softmax(outs[-1], dim=1)[:, 1].cpu().numpy())
            all_labels.extend(batch.y.cpu().numpy())
            if per_iter:
                if per_iter_probs is None:
                    per_iter_probs = [[] for _ in outs]
                for k, o in enumerate(outs):
                    per_iter_probs[k].extend(F.softmax(o, dim=1)[:, 1].cpu().numpy())
    labels = np.array(all_labels)
    res = (np.mean(losses), *calculate_metrics(labels, np.array(all_probs)))
    if per_iter:
        per_iter_p95 = [calculate_metrics(labels, np.array(p))[2] for p in per_iter_probs]
        return (*res, per_iter_p95)
    return res


# --------------------------------------------------------------------------- прогон
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--loops", type=int, default=3)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--epochs", type=int, default=2667)
    ap.add_argument("--virtual-epoch", type=int, default=200)
    ap.add_argument("--loss-iters", type=int, default=0,
                    help="сколько итераций случайно брать в потерю; 0 = все")
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--outdir", default="/home/levos/experiments/2026-10-20_features_v23")
    ap.add_argument("--seed", type=int, default=None,
                    help="зерно генераторов; без него — как раньше, недетерминированно")
    ap.add_argument("--feedback", choices=["none", "soft", "softc", "gate", "hard"],
                    default="none",
                    help="обратная связь выхода на вход: нет / домешать мнение / "
                         "домешать отцентрированное / домножить на мнение / "
                         "пересобрать из признаков")
    ap.add_argument("--keep-input", action="store_true",
                    help="нести исходные признаки в части каналов состояния")
    ap.add_argument("--fc-period", type=int, default=0,
                    help="каждый K-й слой ядра — по полному графу (0 = выключено)")
    ap.add_argument("--fc", choices=["none", "tail", "last"], default="none",
                    help="полносвязный слой: нет / лишним слоем после петли / последним слоем ядра вместо временного")
    ap.add_argument("--grad-ckpt", action="store_true",
                    help="пересчитывать активации петли на обратном ходе (экономия памяти)")
    ap.add_argument("--bench", type=int, default=0, help="режим замера: столько батчей, без обучения")
    a = ap.parse_args()

    if a.seed is not None:
        random.seed(a.seed)
        np.random.seed(a.seed)
        torch.manual_seed(a.seed)
        torch.cuda.manual_seed_all(a.seed)

    device = torch.device(a.device if torch.cuda.is_available() else "cpu")
    tag = a.tag or f"L{a.layers}_N{a.loops}"

    model = LoopedMPNN(IN_DIM, 2, layers=a.layers, loops=a.loops, grad_ckpt=a.grad_ckpt,
                       feedback=a.feedback, fc=a.fc, fc_period=a.fc_period,
                       keep_input=a.keep_input).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)

    train_loader = DataLoader(MediumDataset("train"), batch_size=a.batch,
                              num_workers=a.workers, pin_memory=True)

    # ---- режим замера цены: время шага и пик VRAM, без обучения на длинную
    if a.bench:
        torch.cuda.reset_peak_memory_stats(device)
        t_start, done = None, 0
        for i, batch in enumerate(train_loader):
            if i >= a.bench + 3:
                break
            batch = featurize(batch.to(device))
            x_f, ei_f, b_h, n_r = append_master_vertex(batch)
            opt.zero_grad(set_to_none=True)
            outs = model(x_f, ei_f, n_r, return_all=True, batch_hits=b_h)
            loss = torch.stack([F.cross_entropy(o, batch.y) for o in outs]).mean()
            loss.backward()
            opt.step()
            if i == 2:  # три батча на прогрев
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
                t_start = time.time()
            elif i > 2:
                done += 1
        torch.cuda.synchronize(device)
        dt = time.time() - t_start
        peak = torch.cuda.max_memory_allocated(device) / 2**30
        per_step = dt / max(done, 1)
        epoch_s = per_step * a.virtual_epoch
        print(f"BENCH layers={a.layers} loops={a.loops} batch={a.batch} | "
              f"параметров {n_par} | {per_step*1000:.0f} мс/шаг | пик VRAM {peak:.2f} ГБ | "
              f"эпоха(200 шагов) ~{epoch_s:.0f} с | 2667 эпох ~{epoch_s*2667/3600:.1f} ч", flush=True)
        return

    val_loader = DataLoader(MediumDataset("val"), batch_size=a.batch,
                            num_workers=2, pin_memory=True)
    os.makedirs(f"{a.outdir}/checkpoints", exist_ok=True)
    log_file = os.path.join(a.outdir, f"train_{tag}.log")
    with open(log_file, "w") as f:
        f.write(f"# layers={a.layers} loops={a.loops} batch={a.batch} params={n_par} "
                f"lr={a.lr} loss_iters={a.loss_iters or 'all'} device={a.device} grad_ckpt={a.grad_ckpt} feedback={a.feedback} fc={a.fc} fc_period={a.fc_period} keep_input={a.keep_input} feat=v2.3 seed={a.seed}\n")
        f.write("Epoch | Time_Start | Duration | T_Loss | T_Prec | T_Rec | T_P@R0.95 | "
                "V_Loss | V_Prec | V_Rec | V_P@R0.95 | V_P@R0.95_по_итерациям\n")

    print(f"петля L{a.layers}xN{a.loops} | {device} | batch={a.batch} | параметров {n_par}", flush=True)
    epoch, start = 1, time.time()
    t_labels, t_probs, t_losses = [], [], []
    best = 0.0
    model.train()
    for i, batch in enumerate(train_loader):
        batch = featurize(batch.to(device, non_blocking=True))
        x_f, ei_f, b_h, n_r = append_master_vertex(batch)
        opt.zero_grad(set_to_none=True)
        outs = model(x_f, ei_f, n_r, return_all=True, batch_hits=b_h)
        # потеря после каждой итерации; при loss_iters>0 — случайная подвыборка итераций,
        # последняя итерация берётся всегда
        if a.loss_iters and a.loss_iters < len(outs):
            idx = set(random.sample(range(len(outs)), a.loss_iters))
            idx.add(len(outs) - 1)
            chosen = [outs[k] for k in sorted(idx)]
        else:
            chosen = outs
        loss = torch.stack([F.cross_entropy(o, batch.y) for o in chosen]).mean()
        loss.backward()
        opt.step()

        t_losses.append(loss.item())
        t_probs.extend(F.softmax(outs[-1], dim=1)[:, 1].detach().cpu().numpy())
        t_labels.extend(batch.y.cpu().numpy())

        if (i + 1) % a.virtual_epoch == 0:
            dur = time.time() - start
            t_loss = np.mean(t_losses)
            t_prec, t_rec, t_p95 = calculate_metrics(np.array(t_labels), np.array(t_probs))
            v_loss, v_prec, v_rec, v_p95, v_iter = evaluate(
                model, val_loader, device, per_iter=True
            )
            iters_str = " ".join(f"{p:.4f}" for p in v_iter)
            line = (f"{epoch:04d} | {time.strftime('%H:%M:%S', time.localtime(start))} | {dur:5.1f}s | "
                    f"{t_loss:.4f} | {t_prec:.4f} | {t_rec:.4f} | {t_p95:.4f} | "
                    f"{v_loss:.4f} | {v_prec:.4f} | {v_rec:.4f} | {v_p95:.4f} | {iters_str}")
            print(line, flush=True)
            with open(log_file, "a") as f:
                f.write(line + "\n")
            if v_p95 > best:
                best = v_p95
                torch.save(model.state_dict(), f"{a.outdir}/checkpoints/best_{tag}.pt")
            if epoch % 200 == 0:
                torch.save(model.state_dict(), f"{a.outdir}/checkpoints/{tag}_{epoch}.pt")
            epoch += 1
            if epoch > a.epochs:
                break
            t_labels, t_probs, t_losses = [], [], []
            start = time.time()
            model.train()


if __name__ == "__main__":
    main()
