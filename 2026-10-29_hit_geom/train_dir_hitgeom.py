"""Направление + точка трека в основной потере, исправленная формула (2026-10-28_r0_fixed).

Копия 2026-10-27_r0_cut/train_dir_r0_cut.py с единственной переменой: в `line_distance` расстояние между
прямыми считается как |Δp·(n×m)| / |n×m|, а не как сумма модулей покомпонентных произведений — в исходнике
стояло `(dp * cr).abs().sum(1)`, и это завышало ответ в 1.35 раза по медиане (разбор в
2026-10-27_r0_cut/NOTES.md). Всё остальное — рецепт, данные, вес точки, зерно — как там.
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
from torch_geometric.utils import scatter
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader

sys.path.insert(0, "/home/levos/experiments/2026-09-22_mpnn_loop_k4")
from train_loop import GeneralMPNNConvEdge, EDGE_DIM  # noqa: E402
from train_loop import (LoopedMPNN, MediumDataset, add_features_21_norm,  # noqa: E402
                        append_master_vertex, get_fc_edge_index_with_master,
                        geom_edge_attr_full, HIDDEN, STATS_PATH)

DATA_DIR = "/home/levos/experiments/data_direction_cut"
TYPE_NAMES = {0: "nuatm", 1: "nue2"}
# физические масштабы нормированных t, x, y, z (norm_param исходного h5) и единицы для
# центрированных признаков: 100 нс и 30 м — одинаково по осям, порядок единицы
NORM_STD = torch.tensor([1385.5889, 40.128475, 39.014675, 154.53514])
CENTER_SCALE = torch.tensor([100.0, 30.0, 30.0, 30.0])
C_WATER_PHYS = 0.2254          # м/нс
PHYS_EDGE_DIM = 6


def phys_edge_attr(tzxy, edge_index):
    """Признаки пары хитов в ФИЗИЧЕСКИХ единицах (нс, м), одинаково по осям.

    Стандартные 12 признаков рёбер считаются из нормированных t, x, y, z (время ÷1385 нс,
    x ÷40 м, z ÷154 м), и константа C_WATER = 0.225 м/нс применяется к ним как есть, так что
    «световой конус» там сдвинут в ~35 раз по горизонтали и в ~9 по вертикали. Здесь — честная
    геометрия: Δt, расстояние, невязка светового конуса |Δt| − |Δr|/c и единичный вектор смещения."""
    std = NORM_STD.to(tzxy.device)
    src, dst = edge_index[0], edge_index[1]
    dt = (tzxy[src, 0] - tzxy[dst, 0]) * std[0]
    dr = (tzxy[src, 1:4] - tzxy[dst, 1:4]) * std[1:]
    d = torch.sqrt((dr * dr).sum(-1).clamp(min=1e-6))
    return torch.stack([dt / 100.0, d / 30.0, (dt.abs() - d / C_WATER_PHYS) / 10.0,
                        dr[:, 0] / d, dr[:, 1] / d, dr[:, 2] / d], dim=-1)


class DirDataset(MediumDataset):
    """Тот же бесконечный перемешивающий загрузчик с рёбрами k=4, но по нейтринным шардам."""

    def __init__(self, split="train", k=4):
        super().__init__(split, k)
        self.data_dir = os.path.join(DATA_DIR, split)


def with_k_edges(data, k=4):
    """Рёбра ровно по правилу MediumDataset: |i−j| ≤ k по порядку хитов (он же порядок времени)."""
    n = data.x.size(0)
    if n <= 1:
        data.edge_index = torch.zeros((2, 0), dtype=torch.long)
    else:
        idx = np.arange(n)
        mask = (np.abs(idx[:, None] - idx) <= k) & (idx[:, None] != idx)
        data.edge_index = torch.from_numpy(np.array(np.where(mask))).long()
    return data


class DirLoopedMPNN(LoopedMPNN):
    """Та же петля, что в базе; выход после каждого прохода — направление с мастер-вершины."""

    def __init__(self, layers=2, loops=3, grad_ckpt=False, keep_input=False, in_ch=21, aux_hit=False,
                 nll=False, fc="last", fc_period=0, phys_edges=False, predict_r0=False,
                 hit_geom=False):
        # при nll голова даёт 4 числа: направление (3) и log σ² (1) — неуверенность события
        super().__init__(in_ch, (4 if nll else 3) + (3 if predict_r0 else 0), layers=layers, loops=loops, grad_ckpt=grad_ckpt,
                         feedback="none", fc=fc, fc_period=fc_period, keep_input=keep_input)
        self.phys_edges = phys_edges
        if phys_edges:   # слои ядра заново, с местом под 6 физических признаков рёбер
            self.core = nn.ModuleList([GeneralMPNNConvEdge(HIDDEN, HIDDEN, EDGE_DIM + PHYS_EDGE_DIM)
                                       for _ in range(layers)])
        # вспомогательная голова сигнал/шум по хитам: плотная подсказка, какие хиты несут трек
        # та же форма, что у головы сети сигнал/шум, — чтобы при дообучении в неё переносились веса
        self.hit_head = (nn.Sequential(nn.Linear(HIDDEN, 512), nn.GELU(), nn.Linear(512, 256),
                                       nn.GELU(), nn.Linear(256, 2)) if aux_hit else None)
        # геометрия хита относительно трека: продольная координата s (центрированная по событию)
        # и расстояние до трека ρ, в единицах 30 м. Прямое «время активации хита» проверено и
        # отвергнуто: оно на 98.7 % читается из входного времени (2026-10-29_hit_time).
        self.geom_head = (nn.Sequential(nn.Linear(HIDDEN, 256), nn.GELU(),
                                        nn.Linear(256, 2)) if hit_geom else None)

    def forward(self, x_full, edge_index, num_real, batch_hits):
        tzxy = x_full[:, 1:5].contiguous()
        ea = geom_edge_attr_full(tzxy, edge_index)
        ei_fc = get_fc_edge_index_with_master(batch_hits, num_real)
        ea_fc = geom_edge_attr_full(tzxy, ei_fc)
        if self.phys_edges:
            ea = torch.cat([ea, phys_edge_attr(tzxy, edge_index)], dim=1)
            ea_fc = torch.cat([ea_fc, phys_edge_attr(tzxy, ei_fc)], dim=1)
        h = self.enc(x_full)
        raw = x_full[:, :self.in_ch]
        if self.keep_input:
            h = torch.cat([h, raw], dim=1)
        outs, hit_outs = [], []
        for _ in range(self.loops):
            if self.grad_ckpt and self.training:
                h = checkpoint(self._one_pass, h, edge_index, ea, ei_fc, ea_fc,
                               use_reentrant=False)
            else:
                h = self._one_pass(h, edge_index, ea, ei_fc, ea_fc)
            if self.keep_input:
                h = torch.cat([h[:, :HIDDEN - self.in_ch], raw], dim=1)
            outs.append(self.head(h[num_real:]))   # мастер-вершины: по одной на событие, по порядку
            if self.hit_head is not None:
                o_hit = self.hit_head(h[:num_real])
                if self.geom_head is not None:
                    o_hit = torch.cat([o_hit, self.geom_head(h[:num_real])], dim=1)
                hit_outs.append(o_hit)
        if self.hit_head is not None:
            return outs, hit_outs
        return outs


def init_state(model, sn):
    """Веса для старта с сети сигнал/шум. Энкодер и ядро — из неё; лишние 4 входа (центрированные) и
    6 физических признаков рёбер (они в конце вектора признаков ребра, а он — в конце входа сообщения
    слоя ядра) получают нулевые столбцы, так что в начале сеть считает ровно то же, что сеть сигнал/шум."""
    own = model.state_dict()
    for k, v in sn.items():
        if k.startswith("head."):
            if model.hit_head is not None:
                own["hit_" + k] = v.clone()
        elif k == "enc.0.weight" and own[k].shape != v.shape:
            w = torch.zeros_like(own[k]); w[:, :v.shape[1]] = v; own[k] = w
        elif model.phys_edges and k.startswith("core.") and k.endswith(".f.0.weight") \
                and own[k].shape[1] == v.shape[1] + PHYS_EDGE_DIM:
            w = torch.zeros_like(own[k]); w[:, :v.shape[1]] = v; own[k] = w
        elif k in own and own[k].shape == v.shape:
            own[k] = v.clone()
    return own


def load_signal_noise(tag, device, epoch=1800):
    """Обученная сеть сигнал/шум из главы петель: конфигурация — из заголовка её лога."""
    import re
    loop = "/home/levos/experiments/2026-09-22_mpnn_loop_k4"
    hdr = open(f"{loop}/train_{tag}.log", encoding="utf-8").readline()
    g = lambda k, d="": (re.search(rf"{k}=(\S+)", hdr) or [None, d])[1]  # noqa: E731
    m = LoopedMPNN(21, 2, layers=int(g("layers")), loops=int(g("loops")), fc=g("fc", "none"),
                   fc_period=int(g("fc_period", "0")), feedback=g("feedback", "none"),
                   keep_input=g("keep_input", "False") == "True")
    m.load_state_dict(torch.load(f"{loop}/checkpoints/{tag}_{epoch}.pt", map_location="cpu"))
    return m.to(device).eval()


def filter_batch(fmodel, batch, device, means, stds, thr):
    """Оставляет в каждом событии хиты, которые сеть сигнал/шум считает сигналом (p > thr).
    События, где осталось меньше двух хитов, выбрасываются — направление по ним не определить.
    Возвращает новый батч и счётчики (истинный сигнал оставлен / всего сигнала / оставлено хитов)."""
    with torch.no_grad():
        g = add_features_21_norm(batch.clone().to(device), means, stds)
        x_f, ei, bh, nr = append_master_vertex(g)
        p = F.softmax(fmodel(x_f, ei, nr, return_all=True, batch_hits=bh)[-1], dim=1)[:, 1].cpu()
    keep_all = p > thr
    out, st = [], [0, 0, 0]
    for i, d in enumerate(batch.to_data_list()):
        k = keep_all[batch.ptr[i]:batch.ptr[i + 1]]
        st[0] += int((d.y[k] == 1).sum()); st[1] += int((d.y == 1).sum()); st[2] += int(k.sum())
        if k.sum() < 2:
            continue
        d.x, d.y, d.lab = d.x[k], d.y[k], d.lab[k]
        out.append(with_k_edges(d))
    return (Batch.from_data_list(out) if out else None), st


R0_DIR = "/home/levos/experiments/2026-10-24_track_point"
R0_SCALE = 30.0          # м, тот же порядок, что у центрированных признаков


def load_r0(split):
    """Метки точки трека, индексированные по eid события (NaN там, где метки нет)."""
    d = np.load(f"{R0_DIR}/r0_{split}.npz")
    return torch.from_numpy(d["r0"].astype(np.float32))


def line_distance(p_pred, n_pred, p_true, n_true):
    """Наименьшее расстояние между двумя прямыми, метры. Для почти параллельных прямых формула
    |(Δp·[n×m])| / |n×m| вырождается, поэтому там берётся расстояние от точки до прямой."""
    dp = p_pred - p_true
    cr = torch.linalg.cross(n_pred, n_true, dim=1)
    nc = cr.norm(dim=1)
    # |Δp·(n×m)| / |n×m| — именно модуль скалярного произведения; в исходнике стояла сумма
    # модулей покомпонентных произведений, и она завышала расстояние (28.10, см. NOTES.md)
    skew = (dp * cr).sum(1).abs() / nc.clamp_min(1e-6)
    para = torch.linalg.cross(dp, n_true, dim=1).norm(dim=1) / n_true.norm(dim=1).clamp_min(1e-6)
    return torch.where(nc > 1e-3, skew, para)


def angle_rad(pred, target):
    """Угол между направлениями в радианах, float64. pred не обязан быть нормирован."""
    p = pred.double()
    p = p / p.norm(dim=1, keepdim=True).clamp_min(1e-12)
    t = target.double()
    c = torch.linalg.cross(p, t, dim=1)
    sin = torch.sqrt((c * c).sum(1) + 1e-30)       # eps: конечная производная при a ∥ b
    cos = (p * t).sum(1)
    return torch.atan2(sin, cos)


def weighted_median(x, w):
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    return float(x[o][np.searchsorted(cw, 0.5 * cw[-1])])


def fixed_val_set(size, seed=0):
    """Фиксированная случайная выборка событий val — одна и та же для всех эпох и прогонов."""
    events = []
    for p in sorted(glob.glob(os.path.join(DATA_DIR, "val", "*.pt"))):
        events.extend(torch.load(p, weights_only=False))
    rng = np.random.default_rng(seed)
    pick = np.sort(rng.choice(len(events), size=min(size, len(events)), replace=False))
    return [with_k_edges(events[i]) for i in pick]


def add_centered(batch):
    """Четыре признака хита: смещение от центра своего события по t, x, y, z в физических
    единицах, одинаково по осям. Без них глубокая сеть не уходила с плато «константа»
    (диагностика 13.10): координаты в данных центрированы по кластеру, а не по событию, и
    отнормированы по-разному (z сжат вчетверо сильнее x и y)."""
    std, sc = NORM_STD.to(batch.x.device), CENTER_SCALE.to(batch.x.device)
    tr = batch.x[:, 1:5] * std
    centre = scatter(tr, batch.batch, dim=0, reduce="mean")[batch.batch]
    batch.x = torch.cat([batch.x, (tr - centre) / sc], dim=1)
    return batch


def run_batch(model, batch, device, means, stds, centered=False):
    batch = add_features_21_norm(batch.to(device, non_blocking=True), means, stds)
    if centered:
        batch = add_centered(batch)
    x_f, ei_f, b_h, n_r = append_master_vertex(batch)
    res = model(x_f, ei_f, n_r, b_h)
    outs = res[0] if isinstance(res, tuple) else res
    assert outs[0].size(0) == batch.num_graphs, "мастер-вершин должно быть по одной на событие"
    return batch, res


def evaluate(model, loader, device, means, stds, centered=False):
    model.eval()
    errs_per_pass, typ, w, losses, logs2 = None, [], [], [], []
    with torch.no_grad():
        for batch in loader:
            batch, res = run_batch(model, batch, device, means, stds, centered)
            outs = res[0] if isinstance(res, tuple) else res
            angs = [angle_rad(o[:, :3], batch.n) for o in outs]
            losses.append(torch.stack([a.mean() for a in angs]).mean().item())
            if outs[-1].size(1) >= 4:
                logs2.append(outs[-1][:, 3].float().cpu().numpy())
            if errs_per_pass is None:
                errs_per_pass = [[] for _ in outs]
            for k, a in enumerate(angs):
                errs_per_pass[k].append(torch.rad2deg(a).cpu().numpy())
            typ.append(batch.typ.cpu().numpy())
            w.append(batch.weight.cpu().numpy())
    per_pass = [np.concatenate(e) for e in errs_per_pass]
    e, typ, w = per_pass[-1], np.concatenate(typ), np.concatenate(w)
    return {
        "loss": float(np.degrees(np.mean(losses))),
        "med": float(np.median(e)), "q68": float(np.percentile(e, 68)),
        "q95": float(np.percentile(e, 95)),
        "med_nuatm": float(np.median(e[typ == 0])), "med_nue2": float(np.median(e[typ == 1])),
        "med_w": weighted_median(e, w),
        "per_pass": [float(np.median(p)) for p in per_pass],
        # медиана по половине событий, в которых сеть сама уверена больше всего (по σ)
        "med_conf50": (float(np.median(e[np.argsort(np.concatenate(logs2))[:len(e) // 2]]))
                       if logs2 else float("nan")),
    }


def split_of(batch):
    """Батчи обучения идут из train, валидация — из val; различаем по флагу на батче."""
    return "val" if getattr(batch, "is_val", False) else "train"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--loops", type=int, default=3)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--epochs", type=int, default=1636)
    ap.add_argument("--virtual-epoch", type=int, default=200)
    ap.add_argument("--val-size", type=int, default=4800)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--keep-input", action="store_true")
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--centered", action="store_true",
                    help="добавить 4 признака: смещение хита от центра события (t, x, y, z)")
    ap.add_argument("--norm-pen", type=float, default=0.0,
                    help="штраф (|p|−1)²: угловая потеря не зависит от |p|, без штрафа |p| растёт и обучение замерзает")
    ap.add_argument("--filter", default=None,
                    help="тег обученной сети сигнал/шум: её руками выбрасываются шумовые хиты (двухступенчатая схема)")
    ap.add_argument("--filter-thr", type=float, default=0.5)
    ap.add_argument("--init-from", default=None,
                    help="тег сети сигнал/шум, с весов которой стартует ядро (дообучение)")
    ap.add_argument("--lr-min", type=float, default=None,
                    help="затухание шага по косинусу от --lr до --lr-min за весь прогон (без флага — постоянный)")
    ap.add_argument("--clip", type=float, default=0.0, help="обрезка нормы градиента (0 = нет)")
    ap.add_argument("--nll", action="store_true",
                    help="вторая голова log σ², потеря θ²/σ² + log σ² (Иван Вячеславович, встреча 09.10)")
    ap.add_argument("--phys-edges", action="store_true",
                    help="добавить 6 признаков рёбер в физических единицах (честный световой конус)")
    ap.add_argument("--aux-hit", type=float, default=0.0,
                    help="вес вспомогательной потери сигнал/шум по хитам (0 = выключена)")
    ap.add_argument("--hit-geom", type=float, default=0.0,
                    help="вес плотной подсказки по хитам: s̃ и ρ относительно истинного трека")
    ap.add_argument("--r0-weight", type=float, default=0.0,
                    help="вес второго члена потери: расстояние между прямыми (0 = выключен)")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--outdir", default="/home/levos/experiments/2026-10-13_direction_k4")
    a = ap.parse_args()

    if a.seed is not None:
        random.seed(a.seed)
        np.random.seed(a.seed)
        torch.manual_seed(a.seed)
        torch.cuda.manual_seed_all(a.seed)

    device = torch.device(a.device)
    stats = torch.load(STATS_PATH, weights_only=True)
    means, stds = stats["means"].to(device), stats["stds"].to(device)
    tag = a.tag or f"dir_L{a.layers}_N{a.loops}"

    fc, fc_period = "last", 0
    if a.init_from:
        # архитектура — ровно та, с чьих весов стартуем: из заголовка лога исходной сети
        import re
        hdr = open(f"/home/levos/experiments/2026-09-22_mpnn_loop_k4/train_{a.init_from}.log",
                   encoding="utf-8").readline()
        g = lambda k, d="": (re.search(rf"{k}=(\S+)", hdr) or [None, d])[1]  # noqa: E731
        a.layers, a.loops = int(g("layers")), int(g("loops"))
        fc, fc_period = g("fc", "none"), int(g("fc_period", "0"))
    model = DirLoopedMPNN(a.layers, a.loops, grad_ckpt=a.grad_ckpt, keep_input=a.keep_input,
                          in_ch=25 if a.centered else 21, aux_hit=a.aux_hit > 0, nll=a.nll,
                          fc=fc, fc_period=fc_period, phys_edges=a.phys_edges,
                          predict_r0=a.r0_weight > 0, hit_geom=a.hit_geom > 0).to(device)
    if a.init_from:
        model.load_state_dict(init_state(model, load_signal_noise(a.init_from, "cpu").state_dict()))
    n_par = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs * a.virtual_epoch, eta_min=a.lr_min)
             if a.lr_min is not None else None)

    train_loader = DataLoader(DirDataset("train"), batch_size=a.batch,
                              num_workers=a.workers, pin_memory=True)
    val_events = fixed_val_set(a.val_size)
    assert not (a.hit_geom > 0 and a.aux_hit <= 0), "--hit-geom живёт на голове aux-hit"
    r0_table = ({"train": load_r0("train"), "val": load_r0("val")}
                if (a.r0_weight > 0 or a.hit_geom > 0) else None)
    fmodel = None
    if a.filter:
        fmodel = load_signal_noise(a.filter, device)
        kept, st = [], [0, 0, 0]
        for b in DataLoader(val_events, batch_size=a.batch, shuffle=False):
            fb, s_ = filter_batch(fmodel, b, device, means, stds, a.filter_thr)
            st = [x + y for x, y in zip(st, s_)]
            if fb is not None:
                kept.extend(fb.to_data_list())
        print(f"фильтр {a.filter} p>{a.filter_thr}: на val оставлено событий {len(kept)}/{len(val_events)}, "
              f"сигнала сохранено {st[0] / st[1]:.3f}, чистота оставленного {st[0] / max(st[2], 1):.3f}", flush=True)
        val_events = kept
    val_loader = DataLoader(val_events, batch_size=a.batch, shuffle=False)

    os.makedirs(f"{a.outdir}/checkpoints", exist_ok=True)
    log_file = os.path.join(a.outdir, f"train_{tag}.log")
    with open(log_file, "w") as f:
        f.write(f"# direction layers={a.layers} loops={a.loops} batch={a.batch} params={n_par} "
                f"lr={a.lr} fc={fc} fc_period={fc_period} keep_input={a.keep_input} grad_ckpt={a.grad_ckpt} "
                f"val_size={a.val_size} weight=none loss=angle_f64_all_passes centered={a.centered} "
                f"norm_pen={a.norm_pen} aux_hit={a.aux_hit} filter={a.filter} filter_thr={a.filter_thr} "
                f"init_from={a.init_from} lr_min={a.lr_min} clip={a.clip} nll={a.nll} phys_edges={a.phys_edges} "
                f"r0_weight={a.r0_weight} hit_geom={a.hit_geom} seed={a.seed}\n")
        f.write("Epoch | Time_Start | Duration | T_Loss° | T_Med° | V_Loss° | V_Med° | V_68° | "
                "V_95° | V_Med_nuatm° | V_Med_nue2° | V_Med_взвеш° | V_Med_по_проходам° | V_Med_уверенные50%°\n")
    print(f"направление L{a.layers}xN{a.loops} | {device} | параметров {n_par}", flush=True)

    epoch, start, best = 1, time.time(), float("inf")
    t_losses, t_errs = [], []
    model.train()
    for i, batch in enumerate(train_loader):
        if fmodel is not None:
            batch, _ = filter_batch(fmodel, batch, device, means, stds, a.filter_thr)
            if batch is None:
                continue
        batch, res = run_batch(model, batch, device, means, stds, a.centered)
        outs, hit_outs = res if isinstance(res, tuple) else (res, None)
        angs = [angle_rad(o[:, :3], batch.n) for o in outs]
        if a.nll:
            # θ²/σ² + log σ²; log σ² ограничен, чтобы σ не уходила в ноль или бесконечность
            ls2 = [o[:, 3].double().clamp(-12, 4) for o in outs]
            loss = torch.stack([(ang ** 2 * torch.exp(-l) + l).mean() for ang, l in zip(angs, ls2)]).mean()
        else:
            loss = torch.stack([ang.mean() for ang in angs]).mean()
        if a.norm_pen > 0:
            loss = loss + a.norm_pen * torch.stack([((o[:, :3].norm(dim=1) - 1) ** 2).mean() for o in outs]).mean()
        if hit_outs is not None:
            loss = loss + a.aux_hit * torch.stack([F.cross_entropy(o[:, :2], batch.y)
                                                   for o in hit_outs]).mean()
        if a.r0_weight > 0:
            # точка трека: предсказание проецируется поперёк своего направления (вдоль прямой точка не
            # определена), метка — настоящая точка из Монте-Карло в системе координат хитов
            tgt = r0_table[split_of(batch)][batch.eid.cpu()].to(outs[-1].device)
            good = ~torch.isnan(tgt[:, 0])
            if good.any():
                nd = F.normalize(outs[-1][:, :3], dim=1)
                raw = outs[-1][:, -3:] * R0_SCALE
                p_pred = raw - (raw * nd).sum(1, keepdim=True) * nd
                d = line_distance(p_pred[good].double(), nd[good].double(),
                                  tgt[good].double(), batch.n[good].double())
                loss = loss + a.r0_weight * (d / R0_SCALE).mean()
        if a.hit_geom > 0 and hit_outs is not None:
            tgt = r0_table[split_of(batch)][batch.eid.cpu()].to(outs[-1].device)
            ok = ~torch.isnan(tgt[:, 0])
            tgt = torch.nan_to_num(tgt, nan=0.0)   # NaN у событий без метки не должен
            # расходиться по среднему события даже через нулевой вес
            m = (batch.y == 1) & ok[batch.batch]
            if m.any():
                std = NORM_STD.to(batch.x.device)
                pos = (batch.x[:, 2:5] * std[1:4]).double()
                nh = F.normalize(batch.n.double(), dim=1)[batch.batch]
                dp = pos - tgt.double()[batch.batch]
                s = (dp * nh).sum(1)
                rho = (dp - s[:, None] * nh).norm(dim=1)
                # t₀ события неизвестно, поэтому продольная координата центрируется по его
                # сигнальным хитам; ρ центрировать не нужно, оно от начала отсчёта не зависит
                w = m.double()
                cnt = scatter(w, batch.batch, dim=0, dim_size=batch.num_graphs, reduce="sum")
                sm = scatter(s * w, batch.batch, dim=0, dim_size=batch.num_graphs,
                             reduce="sum") / cnt.clamp_min(1.0)
                tg = torch.stack([(s - sm[batch.batch]) / 30.0, rho / 30.0], dim=1)
                loss = loss + a.hit_geom * torch.stack(
                    [F.smooth_l1_loss(o[:, 2:4].double()[m], tg[m]) for o in hit_outs]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if a.clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
        opt.step()
        if sched is not None:
            sched.step()
        t_losses.append(loss.item())
        t_errs.append(torch.rad2deg(angs[-1]).detach().cpu().numpy())

        if (i + 1) % a.virtual_epoch == 0:
            dur = time.time() - start
            v = evaluate(model, val_loader, device, means, stds, a.centered)
            line = (f"{epoch:04d} | {time.strftime('%H:%M:%S', time.localtime(start))} | "
                    f"{dur:5.1f}s | {np.degrees(np.mean(t_losses)):.3f} | "
                    f"{np.median(np.concatenate(t_errs)):.3f} | {v['loss']:.3f} | {v['med']:.3f} | "
                    f"{v['q68']:.3f} | {v['q95']:.3f} | {v['med_nuatm']:.3f} | "
                    f"{v['med_nue2']:.3f} | {v['med_w']:.3f} | "
                    + " ".join(f"{m:.3f}" for m in v["per_pass"]) + f" | {v['med_conf50']:.3f}")
            print(line, flush=True)
            with open(log_file, "a") as f:
                f.write(line + "\n")
            if v["med"] < best:
                best = v["med"]
                torch.save(model.state_dict(), f"{a.outdir}/checkpoints/best_{tag}.pt")
            if epoch % 200 == 0:
                torch.save(model.state_dict(), f"{a.outdir}/checkpoints/{tag}_{epoch}.pt")
            epoch += 1
            if epoch > a.epochs:
                break
            t_losses, t_errs = [], []
            start = time.time()
            model.train()


if __name__ == "__main__":
    main()
