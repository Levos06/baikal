"""Направление + точка трека + Tres как вторая вспомогательная задача (заказ Льва 17.11.2026).

Побитовая копия train_dir_tp_k3.py (прогон tp_tr_s0 = 1.083° / 0.935 м) с ОДНИМ содержательным
добавлением: поголовная голова, предсказывающая время запаздывания хита t_res, и кусочная потеря
к ней — линейная до tau, дальше логарифмическая, стык гладкий, «десятка перенормирована в
единичку» (просьба Ивана Вячеславовича 13.11). Голова и потеря перенесены дословно из
2026-11-16_tres_aux/train_dir_tres.py, где эта задача дала 0.05° на рецепте без головы точки.

Голова Tres создаётся ПОСЛЕ головы sigma, последней из всех — тогда веса пути направления и
головы точки тянутся из того же потока случайных чисел и в том же порядке, что у tp_tr_s0.

Член Tres добавляется к потере ПОСЛЕ строки `logged = loss`, как и член sigma: тогда столбец
T_Loss журнала остаётся сравнимым с tp_tr_s0, а градиент слагаемого всё равно идёт в ствол
(в отличие от sigma, вход которой отсечён, — здесь отсечения нет, в этом и смысл задачи).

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
                 aux_hit=False, nll=False, fc="last", fc_period=0, predict_point=False,
                 sig_block=False, tres=False):
        # при nll голова даёт 4 числа: направление (3) и log σ² (1) — неуверенность события
        super().__init__(in_ch, (4 if nll else 3) + (3 if predict_point else 0),
                         layers=layers, loops=loops, grad_ckpt=grad_ckpt,
                         feedback="none", fc=fc, fc_period=fc_period, keep_input=keep_input)
        # вспомогательная голова сигнал/шум по хитам: плотная подсказка, какие хиты несут трек
        # та же форма, что у головы сети сигнал/шум, — чтобы при дообучении в неё переносились веса
        self.hit_head = (nn.Sequential(nn.Linear(HIDDEN, 512), nn.GELU(), nn.Linear(512, 256),
                                       nn.GELU(), nn.Linear(256, 2)) if aux_hit else None)
        # голова sigma при --sig-block: та же форма, что у головы направления, но один выход.
        # Создаётся ПОСЛЕ всех остальных модулей — тогда веса пути направления тянутся из того же
        # потока случайных чисел и в том же порядке, что у модели без головы sigma
        # (обоснование и тест тождества — 2026-11-07_sigma_block).
        self.sig_head = (nn.Sequential(nn.Linear(HIDDEN, 512), nn.GELU(),
                                       nn.Linear(512, 256), nn.GELU(),
                                       nn.Linear(256, 1)) if sig_block else None)
        # голова Tres: та же форма, что у головы сигнал/шум, но один выход — время запаздывания
        # хита в НАНОСЕКУНДАХ. Создаётся ПОСЛЕ головы sigma, то есть последней из всех: тогда веса
        # пути направления и головы точки совпадают с tp_tr_s0 при том же зерне.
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
        outs, hit_outs, sig_outs, tres_outs = [], [], [], []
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
            if self.sig_head is not None:
                # ОТСЕЧЁННЫЙ вход: градиент sigma не уходит ни в кодировщик, ни в голову направления
                sig_outs.append(self.sig_head(h[num_real:].detach()))
            if self.tres_head is not None:
                # отсечения НЕТ: градиент этой задачи обязан идти в кодировщик и ядро — в этом смысл
                tres_outs.append(self.tres_head(h[:num_real]))
        if self.tres_head is not None:
            # четвёрка: место 2 по-прежнему sig_outs, поэтому все прежние обращения res[2] целы
            return outs, hit_outs or None, sig_outs or None, tres_outs
        if self.sig_head is not None:
            return outs, hit_outs or None, sig_outs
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
    даёт ровно 1. Проверки тождеств этой функции — 2026-11-16_tres_aux/NOTES.md.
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


R0_DIR = "/home/levos/experiments/2026-10-24_track_point"
POINT_SCALE = 30.0       # м: масштаб выхода головы и нормировка члена потери


def load_r0(split):
    """Метки точки трека, индексированные по eid события (NaN там, где метки нет). eid сквозные по
    исходному набору, поэтому таблица подходит и к шардам ката по сети без пересчёта."""
    d = np.load(f"{R0_DIR}/r0_{split}.npz")
    return torch.from_numpy(d["r0"].astype(np.float32))


def split_of(batch):
    """Батчи обучения идут из train, валидация — из val; различаем по флагу на батче."""
    return "val" if getattr(batch, "is_val", False) else "train"


def line_distance(p_pred, n_pred, p_true, n_true):
    """Наименьшее расстояние МЕЖДУ ДВУМЯ ПРЯМЫМИ, метры — величина, которую 11.11 просили
    поставить в потерю. Формула исправленная: |Δp·[n×m]| / |n×m|, то есть модуль ОДНОГО
    скалярного произведения. В версии 27.10 стояла сумма модулей покомпонентных произведений —
    из-за неё расстояние между прямыми выходило БОЛЬШЕ поперечного промаха, чего быть не может
    (разбор в `2026-10-27_r0_cut`, исправление в `2026-10-28_r0_fixed`).

    Для почти параллельных прямых векторное произведение вырождается — там берётся расстояние
    от точки до прямой. Величина не зависит от того, где точка стоит вдоль СВОЕЙ прямой,
    поэтому проецировать предсказание не нужно."""
    dp = p_pred - p_true
    cr = torch.linalg.cross(n_pred, n_true, dim=1)
    nc = cr.norm(dim=1)
    skew = (dp * cr).sum(1).abs() / nc.clamp_min(1e-6)
    para = torch.linalg.cross(dp, n_true, dim=1).norm(dim=1) / n_true.norm(dim=1).clamp_min(1e-6)
    return torch.where(nc > 1e-3, skew, para)


def transverse_miss(p, r0, n):
    """Поперечный промах точки p до прямой (r0, n), метры. Вдоль прямой положение не определено,
    поэтому меряется только поперёк; скидки за перекос направления эта величина не даёт."""
    return torch.linalg.cross(p - r0, n, dim=1).norm(dim=1) / n.norm(dim=1).clamp_min(1e-9)


def track_points_k3(xyz_m, batch_idx, r0, n, n_graphs):
    """Три точки на ИСТИННОМ треке (r0, n): концы участка, который высвечивают хиты события, и
    середина. Возвращает (E, 3, 3) — по событию три точки по три координаты, метры.

    Правило назначено до прогона и согласовано со Львом 14.11: проекции хитов события на истинный
    трек дают s_min и s_max, точки стоят в s_min, (s_min+s_max)/2, s_max. Предсказание в это
    правило не входит ни одним членом — только истинный трек и координаты хитов, поэтому сеть не
    может подвинуть сами точки. Хиты те, что оставил фильтр сигнал/шум, то есть ровно те, по
    которым считается якорь.

    Почему участок свой у каждого события, а не общий отрезок внутри кластера: длина трека по
    DATA.md меняется в разы (медиана 233 м у nuatm против 156 м у nue2, q10 105 м), и общий
    отрезок ставил бы точки туда, где у события нет ни одного хита."""
    nh = n / n.norm(dim=1, keepdim=True).clamp_min(1e-9)                 # (E,3)
    s = ((xyz_m - r0[batch_idx]) * nh[batch_idx]).sum(dim=1)             # (H,) проекции хитов
    s_min = scatter(s, batch_idx, dim=0, dim_size=n_graphs, reduce="min")
    s_max = scatter(s, batch_idx, dim=0, dim_size=n_graphs, reduce="max")
    ss = torch.stack([s_min, 0.5 * (s_min + s_max), s_max], dim=1)       # (E,3)
    return r0.unsqueeze(1) + ss.unsqueeze(2) * nh.unsqueeze(1)           # (E,3,3)


def pointset_miss(pts, p_pred, n_pred):
    """Среднее расстояние от точек pts (E,K,3) до ПРЕДСКАЗАННОЙ прямой (p_pred, n_pred), метры.

    Расстояние точки до прямой берётся уже существующей transverse_miss — той самой, что проверена
    перебором 13.11. Новое здесь только усреднение по K точкам: Иван Вячеславович сказал
    «суммируем и делим на их количество», то есть среднее расстояний, а не квадратов."""
    k = pts.size(1)
    return torch.stack([transverse_miss(pts[:, j], p_pred, n_pred) for j in range(k)],
                       dim=1).mean(dim=1)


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
    batch = batch.to(device, non_blocking=True)
    # якорь считается ДО построения признаков: в featurize колонки x подменяются признаками
    batch.anchor = scatter(batch.x[:, 2:5] * NORM_STD[1:4].to(device), batch.batch, dim=0, reduce="mean")
    # те же координаты в метрах, по хитам: из них строится участок трека для трёхточечной потери.
    # Берутся здесь по той же причине, что и якорь, — ниже featurize подменяет batch.x признаками.
    batch.xyz_m = batch.x[:, 2:5] * NORM_STD[1:4].to(device)
    batch = featurize(batch)
    if centered:
        batch = add_centered(batch)
    x_f, ei_f, b_h, n_r = append_master_vertex(batch)
    res = model(x_f, ei_f, n_r, b_h)
    outs = res[0] if isinstance(res, tuple) else res
    assert outs[0].size(0) == batch.num_graphs, "мастер-вершин должно быть по одной на событие"
    return batch, res


def evaluate(model, loader, device, centered=False, nll=False, r0_table=None, tres_tau=10.0):
    model.eval()
    errs_per_pass, typ, w, losses, logs2 = None, [], [], [], []
    miss_all, dist_all, pset_all, disc_all = [], [], [], []
    tres_err, tres_err_sig, tres_loss = [], [], []
    with torch.no_grad():
        for batch in loader:
            batch, res = run_batch(model, batch, device, centered)
            outs = res[0] if isinstance(res, tuple) else res
            sig_outs = res[2] if isinstance(res, tuple) and len(res) > 2 else None
            tr_outs = res[3] if isinstance(res, tuple) and len(res) > 3 else None
            if tr_outs is not None:
                err = (tr_outs[-1][:, 0].double() - batch.tres.to(outs[-1].device).double()).abs()
                tres_err.append(err.cpu().numpy())
                tres_err_sig.append(err[batch.y == 1].cpu().numpy())
                tres_loss.append(float(tres_piecewise(err, tres_tau).mean()))
            angs = [angle_rad(o[:, :3], batch.n) for o in outs]
            losses.append(torch.stack([a.mean() for a in angs]).mean().item())
            # ВАЖНО: при голове точки столбец 3 — это уже не log s2, а первая компонента точки.
            # Поэтому log s2 берётся либо из отдельной головы, либо из столбца 3 ТОЛЬКО при --nll.
            if sig_outs is not None:
                logs2.append(sig_outs[-1][:, 0].float().cpu().numpy())
            elif nll and outs[-1].size(1) >= 4:
                logs2.append(outs[-1][:, 3].float().cpu().numpy())
            if r0_table is not None:
                # обе метрики точки считаются тут же, в обучении: 29.10 пришлось мерить точку
                # отдельным проходом, потому что в журнале её не было. Поперечный промах —
                # отчётное число (сравнимо с 0.924 м ступени 10), расстояние между прямыми —
                # то, что минимизируется. Второе НЕ МОЖЕТ быть больше первого: это встроенная
                # проверка на ту самую ошибку в формуле, что нашлась 28.10.
                tgt = r0_table[batch.eid.cpu()].to(outs[-1].device)
                good = ~torch.isnan(tgt[:, 0])
                if good.any():
                    p_pred = batch.anchor + outs[-1][:, -3:] * POINT_SCALE
                    nd = F.normalize(outs[-1][:, :3], dim=1)
                    miss_all.append(transverse_miss(p_pred[good].double(), tgt[good].double(),
                                                    batch.n[good].double()).cpu().numpy())
                    dist_all.append(line_distance(p_pred[good].double(), nd[good].double(),
                                                  tgt[good].double(),
                                                  batch.n[good].double()).cpu().numpy())
                    pts = track_points_k3(batch.xyz_m.double(), batch.batch, tgt.double(),
                                          batch.n.double(), outs[-1].size(0))
                    ps = pointset_miss(pts[good], p_pred[good].double(), nd[good].double())
                    pset_all.append(ps.cpu().numpy())
                    # «скидка за поворот»: насколько трёхточечная величина НИЖЕ честного
                    # поперечного промаха. При верном направлении они равны (проверка 5 теста),
                    # ниже — только за счёт перекоса прямой. Единственная известная слабость этой
                    # потери, измеренная до запуска: при перекосе до 3° и основании перпендикуляра
                    # внутри участка хитов скидка не больше 0.13 %, но если предсказанная точка
                    # уедет далеко от участка — до десятков процентов. Поэтому она в журнале.
                    mi = transverse_miss(p_pred[good].double(), tgt[good].double(),
                                         batch.n[good].double())
                    disc_all.append((100.0 * (mi - ps) / mi.clamp_min(1e-9)).cpu().numpy())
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
        "miss50": (float(np.median(np.concatenate(miss_all))) if miss_all else float("nan")),
        "miss68": (float(np.percentile(np.concatenate(miss_all), 68)) if miss_all else float("nan")),
        "miss90": (float(np.percentile(np.concatenate(miss_all), 90)) if miss_all else float("nan")),
        "dist50": (float(np.median(np.concatenate(dist_all))) if dist_all else float("nan")),
        "dist68": (float(np.percentile(np.concatenate(dist_all), 68)) if dist_all else float("nan")),
        # то, что минимизируется этим прогоном: среднее трёх расстояний, медиана по событиям
        "pset50": (float(np.median(np.concatenate(pset_all))) if pset_all else float("nan")),
        # медиана скидки за поворот, проценты: 0 значит «перекос ничего не выгадывает»
        "disc50": (float(np.median(np.concatenate(disc_all))) if disc_all else float("nan")),
        # Tres: медиана |предсказание − правда| в нс по ОСТАВЛЕННЫМ фильтром хитам и отдельно по
        # тем из них, что истинно сигнальные (чистота отбора 0.98)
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
    ap.add_argument("--sig-block", action="store_true",
                    help="отдельная голова sigma от h.detach(); потеря направления остаётся mean(theta), "
                         "без квадрата и без множителя exp(-log s2) — тождество с прогоном без головы")
    ap.add_argument("--sig-w", type=float, default=1.0, help="вес члена sigma")
    ap.add_argument("--tres-weight", type=float, default=0.0,
                    help="вес вспомогательной потери Tres по хитам (0 = выключена)")
    ap.add_argument("--tres-tau", type=float, default=10.0,
                    help="стык кусочной ошибки Tres в нс: до tau линейно, дальше логарифм")
    ap.add_argument("--point-weight", type=float, default=0.0,
                    help="вес члена потери с точкой трека (0 = головы точки нет вовсе)")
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
                          predict_point=a.point_weight > 0,
                          sig_block=a.sig_block, tres=a.tres_weight > 0).to(device)
    assert not (a.nll and a.sig_block), "--nll и --sig-block вместе бессмысленны: это две разные потери"
    # параметры пути направления = всё, кроме головы sigma
    dir_params = [q for n_, q in model.named_parameters() if not n_.startswith("sig_head.")]
    if a.init_from:
        model.load_state_dict(init_state(model, load_signal_noise(a.init_from, "cpu").state_dict()))
    if a.init_dir:
        # Перенос с полного набора: веса кладутся целиком и строго — расхождение архитектур должно
        # падать здесь, а не оборачиваться тихим обучением с частью весов.
        assert not a.init_from, "--init-dir и --init-from вместе не имеют смысла"
        sd = torch.load(a.init_dir, map_location="cpu")
        # Голова точки — это три ЛИШНИХ выхода ТОЙ ЖЕ головы (4 → 7), поэтому строгая загрузка весов
        # переноса невозможна по построению: у head.4 другая форма, и torch падает с size mismatch.
        # Дефект найден 31.10 замером probe_point_weight.py — до того, как ступень заняла карту.
        # Переносим первые строки head.4 (направление и log σ²), три строки точки ставим в НУЛЬ:
        # тогда на первой эпохе выход головы точки равен нулю — у ступени 7 это ровно якорь, то есть
        # тривиальный ответ, который ступень обязана побить, у 7а — начало координат. В обоих случаях
        # старт определён и одинаков от запуска к запуску, а не случайное смещение на десятки метров.
        # Проверяется, что разошлись РОВНО эти два тензора и ровно по первой оси на 3.
        own = model.state_dict()
        carried, grown, split = {}, [], []
        # Источник переноса — чекпойнт лестницы: голова на 4 выхода (направление 3 + log s2).
        # Здесь голова другая: направление 3 + точка 3, а log s2 вынесен в отдельную голову.
        # Поэтому последний слой головы делится: строки 0-2 -> направление, строка 3 -> sig_head,
        # строки точки ставятся в НУЛЬ (на первой эпохе выход головы точки равен нулю, то есть
        # ответ ровно «якорь» — тривиальный ответ, который прогон обязан побить, и старт
        # одинаков от запуска к запуску). Слои головы до последнего копируются и в sig_head.
        keys4 = [k for k in sd if k.startswith("head.") and sd[k].shape and sd[k].shape[0] == 4]
        if a.sig_block:
            assert len(keys4) == 2, f"ожидались вес и смещение головы на 4 выхода, нашлось {keys4}"
            last = sorted({k.rsplit('.', 1)[0] for k in keys4})
            assert len(last) == 1, last
            last = last[0]
        for k, v in sd.items():
            if a.sig_block and k in keys4:
                filled = torch.zeros_like(own[k])          # строки точки остаются нулевыми
                assert own[k].shape[0] == 6, f"{k}: ожидалось 6 выходов, а не {own[k].shape[0]}"
                filled[:3] = v[:3]
                carried[k] = filled
                carried[k.replace(last, "sig_" + last)] = v[3:].clone()
                split.append(k)
                continue
            if a.sig_block and k.startswith("head."):
                carried["sig_" + k] = v.clone()
                carried[k] = v.clone()
                continue
            if own[k].shape == v.shape:
                carried[k] = v
                continue
            assert k in ("head.4.weight", "head.4.bias"), f"неожиданное расхождение формы: {k}"
            assert own[k].shape[1:] == v.shape[1:] and own[k].shape[0] == v.shape[0] + 3, \
                f"{k}: {tuple(own[k].shape)} против {tuple(v.shape)}"
            filled = torch.zeros_like(own[k])
            filled[:v.shape[0]] = v
            carried[k] = filled
            grown.append(k)
        missing = [k for k in own if k not in carried]
        # Голова Tres новая, в чекпойнте переноса её нет — ей остаётся собственная случайная
        # инициализация. Утверждается, что не хватает РОВНО её: если когда-нибудь не хватит чего-то
        # ещё, прогон упадёт здесь, а не доучится молча с частью весов.
        assert all(k.startswith("tres_head.") for k in missing), \
            f"не хватает не только головы Tres: {[k for k in missing if not k.startswith('tres_head.')]}"
        for k in missing:
            carried[k] = own[k]
        if missing:
            print(f"голова Tres новая, ключей {len(missing)}", flush=True)
        model.load_state_dict(carried, strict=True)
        print(f"перенос: тензоров положено {len(carried)}, расширено нулями {grown}, "
              f"препарировано на направление+sigma {split}", flush=True)
        print(f"старт с весов {a.init_dir}", flush=True)
    n_par = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs * a.virtual_epoch, eta_min=a.lr_min)
             if a.lr_min is not None else None)

    train_loader = DataLoader(DirDataset("train"), batch_size=a.batch,
                              num_workers=a.workers, pin_memory=True)
    val_events = fixed_val_set(a.val_size)
    r0_table = ({"train": load_r0("train"), "val": load_r0("val")}
                if a.point_weight > 0 else None)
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
                f"feat=v2.3 data_dir={a.data_dir} point_weight={a.point_weight} "
                f"point_mode=anchor_pointset_k3 sig_block={a.sig_block} sig_w={a.sig_w} "
                f"tres_w={a.tres_weight} tres_tau={a.tres_tau} "
                f"seed={a.seed}\n")
        f.write("Epoch | Time_Start | Duration | T_Loss° | T_Med° | V_Loss° | V_Med° | V_68° | "
                "V_95° | V_Med_nuatm° | V_Med_nue2° | V_Med_взвеш° | V_Med_по_проходам° | V_Med_уверенные50%°"
                " | Промах50_м | Промах68_м | Промах90_м | Между_прямыми50_м"
                " | Между_прямыми68_м | Трёхточка50_м | Скидка50_%"
                " | Tres_медиана_нс | Tres_медиана_сигнал_нс | Tres_потеря\n")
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
        if isinstance(res, tuple) and len(res) > 3:
            outs, hit_outs, sig_outs, tres_outs = res
        elif isinstance(res, tuple) and len(res) > 2:
            (outs, hit_outs, sig_outs), tres_outs = res, None
        elif isinstance(res, tuple):
            (outs, hit_outs), sig_outs, tres_outs = res, None, None
        else:
            outs, hit_outs, sig_outs, tres_outs = res, None, None, None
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
        if a.point_weight > 0:
            # Якорь — центр масс хитов, которые видит сеть; голова учит только поправку к нему
            # (параметризация прежняя, чтобы число точки было сравнимо с прогонами 11.11 и 13.11).
            # Потеря — ТРЁХТОЧЕЧНАЯ, предложение Ивана Вячеславовича: берём три точки на ИСТИННОМ
            # треке (концы участка хитов и середину) и усредняем расстояния от них до
            # ПРЕДСКАЗАННОЙ прямой. В отличие от поперечного промаха эта величина зависит и от
            # предсказанного направления — и это не недосмотр, а смысл: она требует, чтобы прямые
            # совпали внутри кластера, то есть работает ещё и как угловая потеря. Выделенной точки,
            # «которая заранее неизвестно где», здесь нет — в этом и была его мысль.
            tgt = r0_table[split_of(batch)][batch.eid.cpu()].to(outs[-1].device)
            good = ~torch.isnan(tgt[:, 0])
            if good.any():
                p_pred = batch.anchor + outs[-1][:, -3:] * POINT_SCALE
                nd = F.normalize(outs[-1][:, :3], dim=1)
                pts = track_points_k3(batch.xyz_m.double(), batch.batch, tgt.double(),
                                      batch.n.double(), outs[-1].size(0))
                d = pointset_miss(pts[good], p_pred[good].double(), nd[good].double())
                loss = loss + a.point_weight * (d / POINT_SCALE).mean()
        # в журнал идёт потеря БЕЗ члена sigma: тогда столбец T_Loss сравним с прогонами без головы
        logged = loss
        if tres_outs is not None:
            # Вспомогательная задача Ивана Вячеславовича: предсказать t_res каждого ОСТАВЛЕННОГО
            # фильтром хита. Усреднение по проходам петли — как у потери сигнал/шум. Вес 1 по
            # правилу Льва от 13.11: слагаемые складываются с единичными весами, если не сказано иное.
            # Стоит ПОСЛЕ logged намеренно: T_Loss остаётся сравнимым с tp_tr_s0, а градиент идёт
            # в ствол в полную силу — вход головы, в отличие от sigma, не отсечён.
            tt = batch.tres.to(outs[-1].device).double()
            loss = loss + a.tres_weight * torch.stack(
                [tres_piecewise(o[:, 0].double() - tt, a.tres_tau).mean() for o in tres_outs]).mean()
        if sig_outs is not None:
            # член sigma: theta ОТСЕЧЕНА, вход головы отсечён в forward — градиент этого слагаемого
            # доходит только до параметров sig_head и ни до одного параметра пути направления
            ls2 = [o[:, 0].double().clamp(-12, 4) for o in sig_outs]
            t2 = [ang.detach() ** 2 for ang in angs]
            loss = loss + a.sig_w * torch.stack(
                [(t * torch.exp(-l) + l).mean() for t, l in zip(t2, ls2)]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if a.clip > 0:
            # ОБРЕЗКА ПО ДВУМ ГРУППАМ: общая обрезка делит все градиенты на один множитель, и тогда
            # градиенты sigma влияли бы на длину шага направления — тождество ломалось бы здесь.
            if sig_outs is not None:
                torch.nn.utils.clip_grad_norm_(dir_params, a.clip)
                torch.nn.utils.clip_grad_norm_(model.sig_head.parameters(), a.clip)
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
        opt.step()
        if sched is not None:
            sched.step()
        t_losses.append(logged.item())
        t_errs.append(torch.rad2deg(angs[-1]).detach().cpu().numpy())

        if (i + 1) % a.virtual_epoch == 0:
            dur = time.time() - start
            v = evaluate(model, val_loader, device, a.centered, nll=a.nll,
                         r0_table=(r0_table['val'] if r0_table is not None else None),
                         tres_tau=a.tres_tau)
            line = (f"{epoch:04d} | {time.strftime('%H:%M:%S', time.localtime(start))} | "
                    f"{dur:5.1f}s | {np.degrees(np.mean(t_losses)):.3f} | "
                    f"{np.median(np.concatenate(t_errs)):.3f} | {v['loss']:.3f} | {v['med']:.3f} | "
                    f"{v['q68']:.3f} | {v['q95']:.3f} | {v['med_nuatm']:.3f} | "
                    f"{v['med_nue2']:.3f} | {v['med_w']:.3f} | "
                    + " ".join(f"{m:.3f}" for m in v["per_pass"]) + f" | {v['med_conf50']:.3f}"
                    + f" | {v['miss50']:.3f} | {v['miss68']:.3f} | {v['miss90']:.3f}"
                    + f" | {v['dist50']:.3f} | {v['dist68']:.3f} | {v['pset50']:.3f}"
                    + f" | {v['disc50']:.2f}"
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
