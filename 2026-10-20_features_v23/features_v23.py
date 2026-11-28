"""Признаки v2.3 (2026-10-20_features_v23): v2.2 плюс два признака, которые v2 потерял (диагноз —
2026-10-20_hit_feature_info). Без изменений относительно v2.2 всё остальное.

Исходное описание v2:
Признаки v2: всё в физических единицах (нс, м, ф.э.), без опоры на первый хит, без дублей.

Почему — `AUDIT_FEATURES.md` (18.10): в v1 первый по времени хит, от которого считались 5 признаков,
всегда шумовой; c = 0.225 м/нс применялась к нормированным единицам; расстояния и единичные векторы —
в координатах со сжатым z; q / среднее q делилось на почти ноль.

Хит (5 сырых нормированных q, t, x, y, z — как в данных — плюс производные, см. HIT_NAMES).
Опора R — хит с наибольшим зарядом в событии (сигнал в ~66 % событий против 0 % у первого хита).
Ребро — признаки пары в физических единицах, без дублей (EDGE_NAMES).
Петли i→i в полносвязном графе — отдельная функция `fc_edge_index_no_self`.

Тяжёлые хвосты сжимаются знаковым логарифмом slog(v) = sign(v)·log(1 + |v|).
Нормировка (среднее/СКО) — по смеси train, файл статистик строит `build_stats_v2.py`.
"""
import torch

# norm_param исходного h5: нормированное → физическое
MEAN_QTXYZ = torch.tensor([1.3090903, -2.4726821e-09, 0.69470352, 0.3872664, 32.551441])
STD_QTXYZ = torch.tensor([3.787259, 1385.5889, 40.128475, 39.014675, 154.53514])
C_WATER = 0.2254          # м/нс, фазовая скорость (n = 1.33); вопрос о групповой — в AUDIT_FEATURES.md
CONE_TOL = 5.0            # нс: допуск конуса на рассеяние и разброс времени ФЭУ (подобран в check_v2.py)

# v2.1 (18.10, по итогам check_v2): q → log q (выбросы до 1449σ); центрированные (дубли x, y, z, t до фильтра,
# r = 0.96–0.99) → вектор смещения от опоры R; cos α_R убран (= dz_R / dr_R); среднее расстояние до соседей →
# горизонтальное и вертикальное по отдельности (v1-анизотропия случайно работала как вес, AUC 0.85 против 0.79).
HIT_NAMES = [
    "s2_R", "dt_R", "dr_R", "dx_R", "dy_R", "dz_R", "tof_R",
    "r_xy", "phi", "rho", "cos_theta",
    "mean_dh_neigh", "mean_dz_neigh", "neigh_charge",
    "hits_on_string", "z_span", "n_hits", "duration",
    "cone_frac",                                     # доля хитов события в световом конусе этого хита
    # v2.3: время начала окна события (время первого хита; первый хит всегда шумовой и стоит в начале окна; в v1
    # это входило как «Δt от первого хита» = t − t_start, но t − t_start дублирует t, r = 0.993, — информация в сдвиге
    # t_start, он и подаётся, один на все хиты события); взвешенное среднее расстояние до соседей (горизонталь весит
    # больше: в v1 это получалось случайно из-за нормировки z ÷154 м против x, y ÷40 м)
    "t_start", "mean_dist_neigh_w",
]
# рёбра v2.1: убраны дубли s2 (~ tof, r = 0.993), d (~ |Δz| 0.98, ~ log d монотонно), |Δz|; log d — от d + 1 м
# (повторы того же OM дают d = 0).
# v2.2 (19.10, второй проход check_v2): убраны q / среднее q (дубль log q на нейтрино, r = 0.96 — средний заряд
# события задаёт шум ~1 ф.э., он почти постоянен) и порог «внутри конуса» у ребра (r = −0.965 с невязкой).
# dt_R и tof_R оставлены: Спирмен 0.95 на границе, Пирсон 0.85, расходятся как раз у конуса.
EDGE_NAMES = ["dt", "abs_dt", "log_d", "d_h", "tof", "ux", "uy", "uz", "cos_origin"]
HIT_DIM, EDGE_DIM = 5 + len(HIT_NAMES), len(EDGE_NAMES)


def slog(v):
    return torch.sign(v) * torch.log1p(v.abs())


def phys(x5):
    """Нормированные q, t, x, y, z → q (ф.э.), t (нс), x, y, z (м)."""
    return x5 * STD_QTXYZ.to(x5.device) + MEAN_QTXYZ.to(x5.device)


def _seg_reduce(v, idx, n, how):
    out = torch.zeros((n,) + v.shape[1:], dtype=v.dtype, device=v.device)
    if how == "sum":
        return out.index_add_(0, idx, v)
    big = torch.finfo(v.dtype).max if v.dtype.is_floating_point else torch.iinfo(v.dtype).max
    init = torch.full((n,) + v.shape[1:], -big if how == "amax" else big, dtype=v.dtype, device=v.device)
    return init.scatter_reduce_(0, idx.view(-1, *([1] * (v.dim() - 1))).expand_as(v), v, how, include_self=True)


def event_pairs(b_idx, n_hits_total):
    """Все упорядоченные пары (i, j), i ≠ j, внутри событий; b_idx отсортирован по событиям."""
    counts = torch.bincount(b_idx)
    ptr = torch.cat([counts.new_zeros(1), counts.cumsum(0)[:-1]])
    rep = counts[b_idx]
    row = torch.arange(n_hits_total, device=b_idx.device).repeat_interleave(rep)
    starts = torch.cat([rep.new_zeros(1), rep.cumsum(0)[:-1]])
    ramp = torch.arange(int(rep.sum()), device=b_idx.device) - starts.repeat_interleave(rep)
    col = ptr[b_idx].repeat_interleave(rep) + ramp
    keep = row != col
    return row[keep], col[keep]


def hit_features_raw(x5, b_idx, edge_index):
    """Производные признаки хита в физических единицах, до нормировки. x5 — нормированные q, t, x, y, z."""
    p = phys(x5)
    q, t, xyz = p[:, 0], p[:, 1], p[:, 2:5]
    n = x5.size(0)
    n_ev = int(b_idx.max()) + 1
    ar = torch.arange(n, device=x5.device)

    # опора R — максимальный заряд события (при равенстве — более ранний хит)
    qmax = _seg_reduce(q, b_idx, n_ev, "amax")
    cand = torch.where(q == qmax[b_idx], ar, torch.full_like(ar, n))
    r_idx = _seg_reduce(cand, b_idx, n_ev, "amin")[b_idx]
    dt = t - t[r_idx]
    dxyz = xyz - xyz[r_idx]
    dr = dxyz.norm(dim=1)
    s2_R = slog(((C_WATER * dt) ** 2 - dr ** 2) / 1e4)              # м², ÷(100 м)²
    tof_R = slog((dt - dr / C_WATER) / 10.0)                       # нс, ÷10 нс

    r_xy = xyz[:, :2].norm(dim=1)
    phi = torch.atan2(xyz[:, 1], xyz[:, 0])
    rho = xyz.norm(dim=1)
    cos_theta = xyz[:, 2] / rho.clamp(min=1e-3)

    row, col = edge_index
    de = xyz[row] - xyz[col]
    deg = _seg_reduce(torch.ones_like(q[row]), row, n, "sum").clamp(min=1)
    mean_dh_neigh = _seg_reduce(de[:, :2].norm(dim=1), row, n, "sum") / deg
    mean_dz_neigh = _seg_reduce(de[:, 2].abs(), row, n, "sum") / deg
    neigh_charge = _seg_reduce(q[col], row, n, "sum")

    # гирлянда — по округлённым (x, y) в метрах: OM одной гирлянды стоят на одной вертикали
    key = torch.stack([b_idx.float(), torch.round(xyz[:, 0]), torch.round(xyz[:, 1])], dim=1)
    _, sid = torch.unique(key, dim=0, return_inverse=True)
    ns = int(sid.max()) + 1
    hits_on_string = _seg_reduce(torch.ones_like(q), sid, ns, "sum")[sid]
    z_span = (_seg_reduce(xyz[:, 2], sid, ns, "amax") - _seg_reduce(xyz[:, 2], sid, ns, "amin"))[sid]

    cnt = torch.bincount(b_idx, minlength=n_ev).float()
    n_hits = cnt[b_idx]
    duration = (_seg_reduce(t, b_idx, n_ev, "amax") - _seg_reduce(t, b_idx, n_ev, "amin"))[b_idx]

    # доля хитов события в световом конусе: |Δt| ≤ d / c + допуск
    pi, pj = event_pairs(b_idx, n)
    inside = ((t[pi] - t[pj]).abs() <= (xyz[pi] - xyz[pj]).norm(dim=1) / C_WATER + CONE_TOL).float()
    cone_frac = _seg_reduce(inside, pi, n, "sum") / (n_hits - 1).clamp(min=1)

    t_start = _seg_reduce(t, b_idx, n_ev, "amin")[b_idx]
    w = torch.tensor([1.0, 1.0, 40.0 / 154.0], device=x5.device)       # вес оси z — как в нормировке v1
    mean_dist_neigh_w = _seg_reduce((de * w).norm(dim=1), row, n, "sum") / deg

    return torch.stack([
        s2_R, slog(dt / 100.0), dr / 100.0, dxyz[:, 0] / 30.0, dxyz[:, 1] / 30.0, dxyz[:, 2] / 100.0, tof_R,
        r_xy / 100.0, phi, rho / 100.0, cos_theta,
        mean_dh_neigh / 30.0, mean_dz_neigh / 30.0, slog(neigh_charge),
        hits_on_string, z_span / 100.0, n_hits, slog(duration / 100.0),
        cone_frac,
        t_start / 1000.0, mean_dist_neigh_w / 30.0,
    ], dim=1)




def input5(x5, logq_mean, logq_std):
    """Сырые колонки для сети: q → нормированный log q (в данных q имеет выбросы до 1449σ), t, x, y, z — как есть."""
    # нижняя граница 1e-6 ф.э.: заряд ~0 восстанавливается из нормировки вычитанием почти равных чисел и на GPU
    # бывает ровно 0 → log = −inf → NaN (так упал fclast_L2_N3_v2_s1 19.10 на 27-й эпохе). Наименьший ненулевой
    # заряд в данных 1.4e-6, поэтому граница статистики не меняет.
    lq = (torch.log(phys(x5)[:, 0].clamp(min=1e-6)) - logq_mean) / logq_std
    return torch.cat([lq[:, None], x5[:, 1:5]], dim=1)


def add_features_v2(batch, st):
    """batch.x: 5 нормированных колонок → 5 + len(HIT_NAMES). st — словарь из build_stats_v2.py.
    Нужен batch.edge_index (временной граф) — по нему считаются соседи."""
    x5 = batch.x[:, :5]
    raw = hit_features_raw(x5, batch.batch, batch.edge_index)
    batch.x5 = x5                         # физика рёбер считается из исходных колонок, не из log q
    batch.x = torch.cat([input5(x5, st["logq_mean"], st["logq_std"]),
                         (raw - st["hit_means"]) / (st["hit_stds"] + 1e-8)], dim=1)
    return batch


def edge_attr_v2(x5, edge_index):
    """Признаки пары в физических единицах (EDGE_NAMES). PyG: edge_index[0] = src = j → [1] = dst = i.
    x5 — нормированные q, t, x, y, z (мастер-вершина — центроид, её признаки тоже считаются из него)."""
    p = phys(x5)
    t, xyz = p[:, 1], p[:, 2:5]
    src, dst = edge_index
    dt = t[src] - t[dst]
    diff = xyz[src] - xyz[dst]
    d = diff.norm(dim=1)
    u = torch.where((d > 1e-3)[:, None], diff / d.clamp(min=1e-3)[:, None], torch.zeros_like(diff))
    ni, nj = xyz[dst].norm(dim=1).clamp(min=1e-3), xyz[src].norm(dim=1).clamp(min=1e-3)
    cos_origin = (xyz[dst] * xyz[src]).sum(1) / (ni * nj)
    tof = dt.abs() - d / C_WATER
    return torch.stack([
        slog(dt / 10.0), slog(dt.abs() / 10.0), torch.log((d + 1.0) / 30.0), diff[:, :2].norm(dim=1) / 30.0,
        slog(tof / 10.0), u[:, 0], u[:, 1], u[:, 2], cos_origin,
    ], dim=1)


def fc_edge_index_no_self(b_idx, num_real):
    """Полный граф хит-хит внутри события БЕЗ петель i→i + двунаправленная звезда мастера
    (мастер события k — вершина num_real + k)."""
    row, col = event_pairs(b_idx, num_real)
    hits = torch.arange(num_real, device=b_idx.device)
    masters = num_real + b_idx
    star = torch.stack([torch.cat([hits, masters]), torch.cat([masters, hits])], dim=0)
    return torch.cat([torch.stack([row, col], 0), star], dim=1)
