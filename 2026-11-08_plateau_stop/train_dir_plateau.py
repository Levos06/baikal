"""Направление на v2.3: голова sigma с ВЕРНОЙ блокировкой градиента + расписание темпа по плато
и ранняя остановка по двум порогам.

Копия train_dir_sigblock.py из 2026-11-07_sigma_block (закрытая папка не правится). Отличий три,
все про расписание, сама сеть и потеря не тронуты:

1. КОСИНУСА НЕТ. Прежде темп шёл 1e-3 -> 1e-5 ровно за отведённый бюджет, и из-за этого
   (а) ранняя остановка была невозможна: метрика падала до последней эпохи, потому что до последней
   эпохи падал темп, (б) удлинение прогона само меняло расписание, и сравнивать было не с чем.
   Разбор — 2026-11-08_early_stop_criteria.
2. ДВА ПОРОГА. Сторож смотрит не на сырую V_Med (шум 0.007-0.009 градуса от эпохи к эпохе, четверть
   "улучшений" мельче 0.005), а на скользящую медиану по --smooth эпохам; улучшением считается её
   падение больше --min-delta. Порог 1 (--pat-lr): столько эпох без улучшения — темп делится на
   --lr-factor, но не ниже --lr-min. Порог 2 (--pat-stop): столько эпох без улучшения, когда темп
   уже на полу, — прогон встаёт. Раньше --min-epochs порог 2 не действует.
3. В журнал добавлены три колонки в конец: темп эпохи, сторожевая метрика, счётчик ожидания.
   Первые четырнадцать колонок на прежних местах, старые разборщики логов не ломаются.

Величины порогов взяты не с потолка: по кривым ступени 11 (два зерна, 3272 эпохи) самая длинная
пауза без улучшения, пока обучение шло, — 132 эпохи; в хвосте, где прибавка уже нулевая, паузы
достигают 189-214. Порог 1 = 250 стоит вдвое выше рабочей паузы, порог 2 = 500 — вдвое выше порога 1.
На всех четырёх наших прогонах (818, 1636, два по 3272) эти пороги не срабатывают ни разу.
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
                 aux_hit=False, nll=False, fc="last", fc_period=0, sig_block=False):
        # при nll голова даёт 4 числа: направление (3) и log σ² (1) — неуверенность события
        super().__init__(in_ch, 4 if nll else 3, layers=layers, loops=loops, grad_ckpt=grad_ckpt,
                         feedback="none", fc=fc, fc_period=fc_period, keep_input=keep_input)
        # вспомогательная голова сигнал/шум по хитам: плотная подсказка, какие хиты несут трек
        # та же форма, что у головы сети сигнал/шум, — чтобы при дообучении в неё переносились веса
        self.hit_head = (nn.Sequential(nn.Linear(HIDDEN, 512), nn.GELU(), nn.Linear(512, 256),
                                       nn.GELU(), nn.Linear(256, 2)) if aux_hit else None)
        # голова sigma при --sig-block: та же форма, что у головы направления, но один выход.
        # Форма повторена ради точного препарирования прогонов лестницы: там log s2 — четвёртый
        # канал ровно этой головы, и её веса переносятся сюда один в один (dissect_state).
        # Создаётся ПОСЛЕ всех остальных модулей: тогда веса пути направления тянутся из того же
        # потока случайных чисел и в том же порядке, что у модели без головы sigma.
        self.sig_head = (nn.Sequential(nn.Linear(HIDDEN, 512), nn.GELU(),
                                       nn.Linear(512, 256), nn.GELU(),
                                       nn.Linear(256, 1)) if sig_block else None)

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
        outs, hit_outs, sig_outs = [], [], []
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


def dissect_state(sd, model):
    """Препарирование чекпойнта прогона лестницы (голова на 4 выхода, nll=True) под модель с
    блокировкой (голова на 3 выхода плюс отдельная голова sigma той же формы).

    Перенос ТОЧНЫЙ: первые три строки последнего слоя головы идут в голову направления, четвёртая —
    в последний слой головы sigma; слои головы до последнего копируются в голову sigma целиком.
    Поэтому сразу после загрузки блокированная модель считает И направление, И log s2 ровно теми же
    числами, что исходный прогон; меняется только то, куда течёт градиент."""
    own = model.state_dict()
    keys4 = [k for k in sd if k.startswith("head.") and sd[k].shape and sd[k].shape[0] == 4]
    assert model.sig_head is not None, "препарирование имеет смысл только с --sig-block"
    assert len(keys4) == 2, f"ожидались вес и смещение последнего слоя головы на 4 выхода, нашлось {keys4}"
    last = sorted({k.rsplit('.', 1)[0] for k in keys4})
    assert len(last) == 1, last
    last = last[0]                                   # например "head.4"
    sig_last = "sig_" + last                         # "sig_head.4"
    for k, v in sd.items():
        if k in keys4:
            own[k] = v[:3].clone()
            own[k.replace(last, sig_last)] = v[3:].clone()
        elif k.startswith("head."):
            own["sig_" + k] = v.clone()              # слои головы до последнего — в голову sigma
            own[k] = v.clone()
        else:
            assert k in own and own[k].shape == v.shape, f"не на что положить {k}"
            own[k] = v.clone()
    missing = [k for k in own if k not in sd and not k.startswith("sig_head.")]
    assert not missing, f"остались незаполненные веса: {missing}"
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
        d.x, d.y, d.lab = d.x[k], d.y[k], d.lab[k]
        out.append(with_k_edges(d))
    return (Batch.from_data_list(out) if out else None), st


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


def evaluate(model, loader, device, centered=False):
    model.eval()
    errs_per_pass, typ, w, losses, logs2 = None, [], [], [], []
    with torch.no_grad():
        for batch in loader:
            batch, res = run_batch(model, batch, device, centered)
            outs = res[0] if isinstance(res, tuple) else res
            sig_outs = res[2] if isinstance(res, tuple) and len(res) > 2 else None
            angs = [angle_rad(o[:, :3], batch.n) for o in outs]
            losses.append(torch.stack([a.mean() for a in angs]).mean().item())
            if sig_outs is not None:
                logs2.append(sig_outs[-1][:, 0].float().cpu().numpy())
            elif outs[-1].size(1) == 4:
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
    ap.add_argument("--lr-min", type=float, default=1e-5,
                    help="ПОЛ темпа: ниже него снижения по плато не идут")
    ap.add_argument("--pat-lr", type=int, default=250,
                    help="порог 1: столько эпох без улучшения сторожевой метрики — и темп делится")
    ap.add_argument("--pat-stop", type=int, default=500,
                    help="порог 2: столько эпох без улучшения при темпе на полу — и прогон встаёт")
    ap.add_argument("--lr-factor", type=float, default=3.0, help="делитель темпа на пороге 1")
    ap.add_argument("--smooth", type=int, default=25,
                    help="окно скользящей медианы V_Med: на неё смотрят оба порога")
    ap.add_argument("--min-delta", type=float, default=0.002,
                    help="насколько должна упасть сглаженная метрика, чтобы это считалось улучшением")
    ap.add_argument("--min-epochs", type=int, default=3272,
                    help="раньше этой эпохи порог 2 не действует (решение Льва 08.11: прогон должен "
                         "быть длиннее четверного бюджета)")
    ap.add_argument("--clip", type=float, default=0.0, help="обрезка нормы градиента (0 = нет)")
    ap.add_argument("--nll", action="store_true",
                    help="вторая голова log σ², потеря θ²/σ² + log σ² (Иван Вячеславович, встреча 09.10)")
    ap.add_argument("--sig-block", action="store_true",
                    help="ВЕРНАЯ блокировка: отдельная голова log s2 от h.detach(), потеря направления "
                         "ровно mean(theta) — тождественна прогону без головы (см. шапку файла)")
    ap.add_argument("--sig-w", type=float, default=1.0,
                    help="вес члена sigma; на путь направления не влияет при --sig-block, только на "
                         "скорость обучения самой головы sigma")
    ap.add_argument("--aux-hit", type=float, default=0.0,
                    help="вес вспомогательной потери сигнал/шум по хитам (0 = выключена)")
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
                          sig_block=a.sig_block).to(device)
    assert not (a.nll and a.sig_block), "--nll и --sig-block вместе бессмысленны: это две разные потери"
    # параметры пути направления = всё, кроме головы sigma. Набор должен совпадать с моделью без головы.
    dir_params = [q for n_, q in model.named_parameters() if not n_.startswith("sig_head.")]
    if a.init_from:
        model.load_state_dict(init_state(model, load_signal_noise(a.init_from, "cpu").state_dict()))
    if a.init_dir:
        # Перенос с полного набора: веса кладутся целиком и строго — расхождение архитектур должно
        # падать здесь, а не оборачиваться тихим обучением с частью весов.
        assert not a.init_from, "--init-dir и --init-from вместе не имеют смысла"
        sd = torch.load(a.init_dir, map_location="cpu")
        if a.sig_block and any(v.shape and v.shape[0] == 4 for k, v in sd.items() if k.startswith("head.")):
            # чекпойнт прогона лестницы (nll=True): препарируем — направление и sigma переносятся точно
            model.load_state_dict(dissect_state(sd, model), strict=True)
            print(f"ПРЕПАРИРОВАН чекпойнт лестницы {a.init_dir}: голова на 4 выхода разделена на "
                  f"направление (3) и отдельную голову sigma (1), веса перенесены один в один",
                  flush=True)
        else:
            model.load_state_dict(sd, strict=True)
            print(f"старт с весов {a.init_dir}", flush=True)
    n_par = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    # Косинуса здесь нет совсем: темп меняет только сторож по плато (см. шапку файла).
    # Привязка темпа к бюджету делала невозможной и раннюю остановку, и удлинение прогона.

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
                f"sig_block={a.sig_block} sig_w={a.sig_w} "
                f"sched=plateau pat_lr={a.pat_lr} pat_stop={a.pat_stop} lr_factor={a.lr_factor} "
                f"smooth={a.smooth} min_delta={a.min_delta} min_epochs={a.min_epochs} max_epochs={a.epochs} "
                f"feat=v2.3 data_dir={a.data_dir} seed={a.seed}\n")
        f.write("Epoch | Time_Start | Duration | T_Loss° | T_Med° | V_Loss° | V_Med° | V_68° | "
                "V_95° | V_Med_nuatm° | V_Med_nue2° | V_Med_взвеш° | V_Med_по_проходам° | V_Med_уверенные50%° | "
                "Темп | Сторож° | Ждём\n")
    print(f"направление L{a.layers}xN{a.loops} | {device} | параметров {n_par}", flush=True)

    epoch, start, best = 1, time.time(), float("inf")
    hist, best_w, wait, stop_now = [], float("inf"), 0, False
    t_losses, t_errs = [], []
    model.train()
    for i, batch in enumerate(train_loader):
        if fmodel is not None:
            batch, _ = filter_batch(fmodel, batch, device, a.filter_thr)
            if batch is None:
                continue
        batch, res = run_batch(model, batch, device, a.centered)
        if isinstance(res, tuple) and len(res) > 2:
            outs, hit_outs, sig_outs = res
        elif isinstance(res, tuple):
            (outs, hit_outs), sig_outs = res, None
        else:
            outs, hit_outs, sig_outs = res, None, None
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
        # записываем в журнал потерю БЕЗ члена sigma: тогда столбец T_Loss сравним с прогонами без головы
        logged = loss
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
            # ОБРЕЗКА ПО ДВУМ ГРУППАМ. Общая обрезка считает норму по всем параметрам сразу и делит
            # на один множитель — тогда градиенты sigma влияли бы на длину шага направления, и
            # тождество с прогоном без головы ломалось бы именно здесь.
            if sig_outs is not None:
                torch.nn.utils.clip_grad_norm_(dir_params, a.clip)
                torch.nn.utils.clip_grad_norm_(model.sig_head.parameters(), a.clip)
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip)
        opt.step()
        t_losses.append(logged.item())
        t_errs.append(torch.rad2deg(angs[-1]).detach().cpu().numpy())

        if (i + 1) % a.virtual_epoch == 0:
            dur = time.time() - start
            v = evaluate(model, val_loader, device, a.centered)
            lr_used = opt.param_groups[0]["lr"]
            hist.append(v["med"])
            watch = float(np.median(hist[-a.smooth:]))
            if watch < best_w - a.min_delta:
                best_w, wait = watch, 0
            else:
                wait += 1
            at_floor = lr_used <= a.lr_min * (1 + 1e-9)
            if wait >= a.pat_lr and not at_floor:
                lr_new = max(lr_used / a.lr_factor, a.lr_min)
                for g in opt.param_groups:
                    g["lr"] = lr_new
                print(f"ПОРОГ 1 на эпохе {epoch}: {wait} эпох без улучшения сторожевой метрики "
                      f"({watch:.4f}, лучшая {best_w:.4f}) -> темп {lr_used:.3e} -> {lr_new:.3e}", flush=True)
                wait = 0
            elif wait >= a.pat_stop and at_floor and epoch >= a.min_epochs:
                print(f"ПОРОГ 2 на эпохе {epoch}: {wait} эпох без улучшения при темпе на полу "
                      f"{lr_used:.3e} -> ОСТАНОВКА. Лучшая сырая метрика {best:.4f}", flush=True)
                stop_now = True
            line = (f"{epoch:04d} | {time.strftime('%H:%M:%S', time.localtime(start))} | "
                    f"{dur:5.1f}s | {np.degrees(np.mean(t_losses)):.3f} | "
                    f"{np.median(np.concatenate(t_errs)):.3f} | {v['loss']:.3f} | {v['med']:.3f} | "
                    f"{v['q68']:.3f} | {v['q95']:.3f} | {v['med_nuatm']:.3f} | "
                    f"{v['med_nue2']:.3f} | {v['med_w']:.3f} | "
                    + " ".join(f"{m:.3f}" for m in v["per_pass"]) + f" | {v['med_conf50']:.3f}"
                    + f" | {lr_used:.2e} | {watch:.3f} | {wait:d}")
            print(line, flush=True)
            with open(log_file, "a") as f:
                f.write(line + "\n")
            if v["med"] < best:
                best = v["med"]
                torch.save(model.state_dict(), f"{a.outdir}/checkpoints/best_{tag}.pt")
            if epoch % 200 == 0:
                torch.save(model.state_dict(), f"{a.outdir}/checkpoints/{tag}_{epoch}.pt")
            epoch += 1
            if stop_now or epoch > a.epochs:
                break
            t_losses, t_errs = [], []
            start = time.time()
            model.train()


if __name__ == "__main__":
    main()
