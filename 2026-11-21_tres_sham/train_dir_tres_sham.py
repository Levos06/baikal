"""Направление + предсказание Tres как вспомогательная задача (просьба Ивана Вячеславовича 13.11).

Побитовая копия train_dir_lad.py (ступень 11) с ОДНИМ содержательным добавлением: поголовная
голова, предсказывающая время запаздывания хита t_res, и кусочная потеря к ней — линейная до
tau, дальше логарифмическая, стык гладкий, «десятка перенормирована в единицу» (деление на tau).
Слова Ивана Вячеславовича 13.11: «тебе нужно предсказывать его кусочно: до 10 нс или 20 нс
использовать линейную функцию ошибки, при больших делать логарифмическую ошибку. И сшивать их
непрерывно… И при этом десятку можно перенормировать в единичку для правильного масштаба».

Голова tres создаётся ПОСЛЕ всех остальных модулей — тогда веса пути направления тянутся из того
же потока случайных чисел и в том же порядке, что у контроля без неё (довод и проверка —
2026-11-07_sigma_block).

Исходная шапка копии:
Направление на признаках v2.3, обучение по кат-шардам (2026-10-28_input_v23).

Копия 2026-10-24_direction_v23/train_dir_v23.py с единственной содержательной переменой: данные берутся
из папки, заданной ключом --data-dir (по умолчанию кат-шарды `data_direction_cut`), и эта папка пишется
в заголовок лога. Всё остальное — признаки v2.3, класс петли, мастер-вершина, фильтр хитов, потеря —
как в исходнике.

Нужно, чтобы сравнить вход v1 и v2.3 при одном и том же рецепте: сегодняшний рецепт считает по кат-шардам,
а линия v2.3 считалась по полному набору, и прямое сравнение чисел было бы сравнением трёх разниц сразу.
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
from train_loop import MediumDataset  # noqa: E402

sys.path.insert(0, "/home/levos/experiments/2026-10-20_features_v23")
import features_v23 as F2  # noqa: E402
from train_sn_v23 import (LoopedMPNN, HIDDEN, IN_DIM,  # noqa: E402
                          append_master_vertex, edge_feats, featurize)

V23_DIR = "/home/levos/experiments/2026-10-20_features_v23"

DATA_DIR = "/home/levos/experiments/data_direction_cut"   # по умолчанию кат-шарды; см. --data-dir
TYPE_NAMES = {0: "nuatm", 1: "nue2"}
# физические масштабы нормированных t, x, y, z (norm_param исходного h5) и единицы для
# центрированных признаков: 100 нс и 30 м — одинаково по осям, порядок единицы
NORM_STD = torch.tensor([1385.5889, 40.128475, 39.014675, 154.53514])
CENTER_SCALE = torch.tensor([100.0, 30.0, 30.0, 30.0])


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

    def __init__(self, layers=2, loops=3, grad_ckpt=False, keep_input=False, in_ch=IN_DIM,
                 aux_hit=False, nll=False, fc="last", fc_period=0, tres=False):
        # при nll голова даёт 4 числа: направление (3) и log σ² (1) — неуверенность события
        super().__init__(in_ch, 4 if nll else 3, layers=layers, loops=loops, grad_ckpt=grad_ckpt,
                         feedback="none", fc=fc, fc_period=fc_period, keep_input=keep_input)
        # вспомогательная голова сигнал/шум по хитам: плотная подсказка, какие хиты несут трек
        # та же форма, что у головы сети сигнал/шум, — чтобы при дообучении в неё переносились веса
        self.hit_head = (nn.Sequential(nn.Linear(HIDDEN, 512), nn.GELU(), nn.Linear(512, 256),
                                       nn.GELU(), nn.Linear(256, 2)) if aux_hit else None)
        # голова Tres: та же форма, что у головы сигнал/шум, но один выход — время запаздывания
        # хита в НАНОСЕКУНДАХ. Создаётся ПОСЛЕДНЕЙ, чтобы веса всех прежних модулей совпали с
        # контролем lad_trc при том же зерне.
        self.tres_head = (nn.Sequential(nn.Linear(HIDDEN, 512), nn.GELU(), nn.Linear(512, 256),
                                        nn.GELU(), nn.Linear(256, 1)) if tres else None)

    def forward(self, x_full, edge_index, num_real, batch_hits):
        ea = edge_feats(x_full, edge_index)
        # полный граф — ровно тот, на котором училась база v2.3 (с мастером, без петель i→i):
        # иначе перенесённые веса на старте считали бы не то же самое
        ei_fc = F2.fc_edge_index_no_self(batch_hits, num_real)
        ea_fc = edge_feats(x_full, ei_fc)
        h = self.enc(x_full)
        raw = x_full[:, :self.in_ch]
        if self.keep_input:
            h = torch.cat([h, raw], dim=1)
        outs, hit_outs, tres_outs = [], [], []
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
                hit_outs.append(self.hit_head(h[:num_real]))
            if self.tres_head is not None:
                tres_outs.append(self.tres_head(h[:num_real]))
        if self.tres_head is not None:
            return outs, hit_outs, tres_outs
        if self.hit_head is not None:
            return outs, hit_outs
        return outs


def init_state(model, sn):
    """Веса для старта с сети сигнал/шум на v2.3. Признаки у неё и у нас одни и те же, поэтому энкодер и
    ядро переносятся без подгонки форм; расходятся только головы. Голова сигнал/шум уходит во
    вспомогательную голову по хитам, своя голова направления остаётся инициализированной случайно.
    Лишние 4 входа (центрированные признаки) получают нулевые столбцы."""
    own = model.state_dict()
    for k, v in sn.items():
        if k.startswith("head."):
            if model.hit_head is not None:
                own["hit_" + k] = v.clone()
        elif k == "enc.0.weight" and own[k].shape != v.shape:
            w = torch.zeros_like(own[k]); w[:, :v.shape[1]] = v; own[k] = w
        elif k in own and own[k].shape == v.shape:
            own[k] = v.clone()
    return own


def load_signal_noise(tag, device, epoch=1800):
    """Обученная сеть сигнал/шум на признаках v2.3: конфигурация — из заголовка её лога."""
    import re
    hdr = open(f"{V23_DIR}/train_{tag}.log", encoding="utf-8").readline()
    g = lambda k, d="": (re.search(rf"{k}=(\S+)", hdr) or [None, d])[1]  # noqa: E731
    assert g("feat") == "v2.3", f"{tag}: признаки не v2.3, а {g('feat')}"
    m = LoopedMPNN(IN_DIM, 2, layers=int(g("layers")), loops=int(g("loops")), fc=g("fc", "none"),
                   fc_period=int(g("fc_period", "0")), feedback=g("feedback", "none"),
                   keep_input=g("keep_input", "False") == "True")
    m.load_state_dict(torch.load(f"{V23_DIR}/checkpoints/{tag}_{epoch}.pt", map_location="cpu"))
    return m.to(device).eval()


def filter_batch(fmodel, batch, device, thr):
    """Оставляет в каждом событии хиты, которые сеть сигнал/шум считает сигналом (p > thr).
    События, где осталось меньше двух хитов, выбрасываются — направление по ним не определить.
    Возвращает новый батч и счётчики (истинный сигнал оставлен / всего сигнала / оставлено хитов)."""
    with torch.no_grad():
        g = featurize(batch.clone().to(device))
        x_f, ei, bh, nr = append_master_vertex(g)
        p = F.softmax(fmodel(x_f, ei, nr, return_all=True, batch_hits=bh)[-1], dim=1)[:, 1].cpu()
    keep_all = p > thr
    out, st = [], [0, 0, 0]
    for i, d in enumerate(batch.to_data_list()):
        k = keep_all[batch.ptr[i]:batch.ptr[i + 1]]
        st[0] += int((d.y[k] == 1).sum()); st[1] += int((d.y == 1).sum()); st[2] += int(k.sum())
        if k.sum() < 2:
            continue
        # ВАЖНО: t_res — признак хита, и при отборе хитов он обязан резаться вместе с ними,
        # иначе длины разойдутся и потеря считалась бы по чужим хитам
        d.x, d.y, d.lab, d.tres = d.x[k], d.y[k], d.lab[k], d.tres[k]
        out.append(with_k_edges(d))
    return (Batch.from_data_list(out) if out else None), st


def tres_piecewise(err, tau):
    """Кусочная ошибка Ивана Вячеславовича: линейная до tau, дальше логарифмическая, стык гладкий.

    u = |err| / tau;  f(u) = u при u <= 1 и 1 + log(u) при u > 1.
    Непрерывна в стыке (оба куска дают 1) и имеет непрерывную производную (слева 1, справа 1/u = 1).
    Деление на tau — это и есть «десятку перенормировать в единичку»: при tau = 10 нс ошибка в 10 нс
    даёт ровно 1. Смысл логарифма — его собственными словами: «там есть хиты, для которых большие
    времена срабатывания, и там сеть будет очень сильно ошибаться, потому что их в принципе
    посчитать правильно нельзя. Поэтому нужно сглаживать».
    """
    u = err.abs() / tau
    return torch.where(u <= 1.0, u, 1.0 + torch.log(u.clamp_min(1e-12)))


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


def run_batch(model, batch, device, centered=False):
    batch = featurize(batch.to(device, non_blocking=True))
    if centered:
        batch = add_centered(batch)
    x_f, ei_f, b_h, n_r = append_master_vertex(batch)
    res = model(x_f, ei_f, n_r, b_h)
    outs = res[0] if isinstance(res, tuple) else res
    assert outs[0].size(0) == batch.num_graphs, "мастер-вершин должно быть по одной на событие"
    return batch, res


def evaluate(model, loader, device, centered=False, tres_tau=10.0):
    model.eval()
    errs_per_pass, typ, w, losses, logs2 = None, [], [], [], []
    tres_err, tres_err_sig, tres_loss = [], [], []
    with torch.no_grad():
        for batch in loader:
            batch, res = run_batch(model, batch, device, centered)
            outs = res[0] if isinstance(res, tuple) else res
            tr_outs = res[2] if isinstance(res, tuple) and len(res) > 2 else None
            if tr_outs is not None:
                err = (tr_outs[-1][:, 0].double() - batch.tres.to(outs[-1].device).double()).abs()
                tres_err.append(err.cpu().numpy())
                tres_err_sig.append(err[batch.y == 1].cpu().numpy())
                tres_loss.append(float(tres_piecewise(err, tres_tau).mean()))
            angs = [angle_rad(o[:, :3], batch.n) for o in outs]
            losses.append(torch.stack([a.mean() for a in angs]).mean().item())
            if outs[-1].size(1) == 4:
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
        # Tres: медиана |предсказание − правда| в нс по ОСТАВЛЕННЫМ фильтром хитам и отдельно по
        # тем из них, что истинно сигнальные (чистота отбора 0.98, см. NOTES.md)
        "tres_med": float(np.median(np.concatenate(tres_err))) if tres_err else float("nan"),
        "tres_med_sig": (float(np.median(np.concatenate(tres_err_sig)))
                         if tres_err_sig and len(np.concatenate(tres_err_sig)) else float("nan")),
        "tres_loss": float(np.mean(tres_loss)) if tres_loss else float("nan"),
    }


def main():
    global DATA_DIR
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
    ap.add_argument("--init-dir", default=None,
                    help="путь к чекпойнту сети НАПРАВЛЕНИЯ на v2.3, с весов которой стартует прогон "
                         "(перенос с полного набора на шарды ката; архитектура обязана совпадать)")
    ap.add_argument("--lr-min", type=float, default=None,
                    help="затухание шага по косинусу от --lr до --lr-min за весь прогон (без флага — постоянный)")
    ap.add_argument("--clip", type=float, default=0.0, help="обрезка нормы градиента (0 = нет)")
    ap.add_argument("--nll", action="store_true",
                    help="вторая голова log σ², потеря θ²/σ² + log σ² (Иван Вячеславович, встреча 09.10)")
    ap.add_argument("--aux-hit", type=float, default=0.0,
                    help="вес вспомогательной потери сигнал/шум по хитам (0 = выключена)")
    ap.add_argument("--tres-weight", type=float, default=0.0,
                    help="вес вспомогательной потери Tres по хитам (0 = выключена)")
    ap.add_argument("--tres-sham", action="store_true",
                    help="бессмысленная цель: t_res переставляются внутри батча (значения настоящие, "
                         "привязка к хиту уничтожена) — контроль «помогает ли любая плотная задача»")
    ap.add_argument("--tres-tau", type=float, default=10.0,
                    help="стык кусочной ошибки Tres в нс: до tau линейно, дальше логарифм")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--outdir", default="/home/levos/experiments/2026-10-28_input_v23")
    ap.add_argument("--data-dir", default=DATA_DIR,
                    help="папка шардов: кат-шарды или полный набор; пишется в заголовок лога")
    a = ap.parse_args()
    DATA_DIR = a.data_dir

    if a.seed is not None:
        random.seed(a.seed)
        np.random.seed(a.seed)
        torch.manual_seed(a.seed)
        torch.cuda.manual_seed_all(a.seed)

    device = torch.device(a.device)
    tag = a.tag or f"dir_L{a.layers}_N{a.loops}"

    fc, fc_period = "last", 0
    if a.init_from:
        # архитектура — ровно та, с чьих весов стартуем: из заголовка лога исходной сети
        import re
        hdr = open(f"{V23_DIR}/train_{a.init_from}.log",
                   encoding="utf-8").readline()
        g = lambda k, d="": (re.search(rf"{k}=(\S+)", hdr) or [None, d])[1]  # noqa: E731
        a.layers, a.loops = int(g("layers")), int(g("loops"))
        fc, fc_period = g("fc", "none"), int(g("fc_period", "0"))
    model = DirLoopedMPNN(a.layers, a.loops, grad_ckpt=a.grad_ckpt, keep_input=a.keep_input,
                          in_ch=IN_DIM + 4 if a.centered else IN_DIM,
                          aux_hit=a.aux_hit > 0, nll=a.nll, fc=fc, fc_period=fc_period,
                          tres=a.tres_weight > 0).to(device)
    if a.init_from:
        model.load_state_dict(init_state(model, load_signal_noise(a.init_from, "cpu").state_dict()))
    if a.init_dir:
        # Перенос с полного набора: веса кладутся целиком и строго — расхождение архитектур должно
        # падать здесь, а не оборачиваться тихим обучением с частью весов.
        assert not a.init_from, "--init-dir и --init-from вместе не имеют смысла"
        sd = torch.load(a.init_dir, map_location="cpu")
        own = model.state_dict()
        missing = [k for k in own if k not in sd]
        assert all(k.startswith("tres_head.") for k in missing), \
            f"в чекпойнте нет не только головы Tres: {[k for k in missing if not k.startswith('tres_head.')]}"
        assert not [k for k in sd if k not in own], f"лишние веса в чекпойнте: {[k for k in sd if k not in own]}"
        for k in missing:
            sd[k] = own[k]
        model.load_state_dict(sd, strict=True)
        print(f"старт с весов {a.init_dir}; голова Tres новая, ключей {len(missing)}", flush=True)
    n_par = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs * a.virtual_epoch, eta_min=a.lr_min)
             if a.lr_min is not None else None)
    sham_gen = torch.Generator().manual_seed(a.seed if a.seed is not None else 0)

    train_loader = DataLoader(DirDataset("train"), batch_size=a.batch,
                              num_workers=a.workers, pin_memory=True)
    val_events = fixed_val_set(a.val_size)
    fmodel = None
    if a.filter:
        fmodel = load_signal_noise(a.filter, device)
        kept, st = [], [0, 0, 0]
        for b in DataLoader(val_events, batch_size=a.batch, shuffle=False):
            fb, s_ = filter_batch(fmodel, b, device, a.filter_thr)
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
                f"init_from={a.init_from} init_dir={a.init_dir} lr_min={a.lr_min} clip={a.clip} nll={a.nll} "
                f"feat=v2.3 data_dir={a.data_dir} tres_w={a.tres_weight} tres_tau={a.tres_tau} "
                f"tres_sham={a.tres_sham} "
                f"seed={a.seed}\n")
        f.write("Epoch | Time_Start | Duration | T_Loss° | T_Med° | V_Loss° | V_Med° | V_68° | "
                "V_95° | V_Med_nuatm° | V_Med_nue2° | V_Med_взвеш° | V_Med_по_проходам° | V_Med_уверенные50%° | "
                "Tres_медиана_нс | Tres_медиана_сигнал_нс | Tres_потеря\n")
    print(f"направление L{a.layers}xN{a.loops} | {device} | параметров {n_par}", flush=True)

    epoch, start, best = 1, time.time(), float("inf")
    t_losses, t_errs = [], []
    model.train()
    for i, batch in enumerate(train_loader):
        if fmodel is not None:
            batch, _ = filter_batch(fmodel, batch, device, a.filter_thr)
            if batch is None:
                continue
        batch, res = run_batch(model, batch, device, a.centered)
        if isinstance(res, tuple) and len(res) > 2:
            outs, hit_outs, tres_outs = res
        elif isinstance(res, tuple):
            (outs, hit_outs), tres_outs = res, None
        else:
            outs, hit_outs, tres_outs = res, None, None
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
            loss = loss + a.aux_hit * torch.stack([F.cross_entropy(o, batch.y) for o in hit_outs]).mean()
        if tres_outs is not None:
            # Вспомогательная задача Ивана Вячеславовича: предсказать t_res каждого ОСТАВЛЕННОГО
            # фильтром хита. Усреднение по проходам петли — как у потери сигнал/шум. Вес 1 по
            # правилу Льва от 13.11: слагаемые складываются с единичными весами, если не сказано иное.
            tt = batch.tres.to(outs[-1].device).double()
            if a.tres_sham:
                # Бессмысленная цель: биективная перестановка t_res по всем хитам батча (48 событий),
                # генератор с фиксированным зерном — перестановки воспроизводимы. Значения настоящие
                # и распределение то же, но соответствие «хит → его t_res» уничтожено.
                perm = torch.randperm(tt.numel(), generator=sham_gen)
                tt = tt[perm.to(tt.device)]
            loss = loss + a.tres_weight * torch.stack(
                [tres_piecewise(o[:, 0].double() - tt, a.tres_tau).mean() for o in tres_outs]).mean()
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
            v = evaluate(model, val_loader, device, a.centered, a.tres_tau)
            line = (f"{epoch:04d} | {time.strftime('%H:%M:%S', time.localtime(start))} | "
                    f"{dur:5.1f}s | {np.degrees(np.mean(t_losses)):.3f} | "
                    f"{np.median(np.concatenate(t_errs)):.3f} | {v['loss']:.3f} | {v['med']:.3f} | "
                    f"{v['q68']:.3f} | {v['q95']:.3f} | {v['med_nuatm']:.3f} | "
                    f"{v['med_nue2']:.3f} | {v['med_w']:.3f} | "
                    + " ".join(f"{m:.3f}" for m in v["per_pass"]) + f" | {v['med_conf50']:.3f}"
                    + f" | {v['tres_med']:.3f} | {v['tres_med_sig']:.3f} | {v['tres_loss']:.4f}")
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
