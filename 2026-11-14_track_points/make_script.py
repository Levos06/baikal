#!/usr/bin/env python3
"""Сборка `train_dir_tp_k3.py` правкой по месту копии идущего скрипта, с проверкой каждой замены.

Заказ Льва 14.11.2026: взять предложение Ивана Вячеславовича (встреча 13.11, 16:34) —
«берём фиксированный набор точек внутри кластера, где у нас всё это происходило, на настоящем
треке, и считаем из них расстояние до предсказанного трека; суммируем и делим на их количество».
Формализация согласована в чате 14.11: K = 3, точки — концы участка, который высвечивают хиты
события на истинном треке, и середина этого участка; усредняются расстояния, не квадраты.

Основа — ровно тот скрипт, что считает сейчас на 64 (`2026-11-13_point_transverse/train_dir_pt_tr.py`,
md5 af7b975584f4db5bcf8d78a806738d28), он лежит рядом как `src_train_dir_pt_tr.py`. Закрытый
эксперимент не правится, флага «старое/новое» в один файл не вводится (CLAUDE.md).

Групп правок семь, замен девять. Градиент меняет ОДНА группа (№3); остальные — проводка данных к ней (1, 2) и отчётность
(4–7), которая на обучение не влияет.

  1. ПРОВОДКА: рядом с якорем запоминаются координаты хитов в метрах (`batch.xyz_m`). Якорь уже
     считается до `featurize` из тех же столбцов, потому что `featurize` подменяет `batch.x`;
     отрезок строится по тем же хитам, которые видит сеть (их оставил фильтр сигнал/шум).
  2. НОВАЯ ФУНКЦИЯ `track_points_k3` — три точки на ИСТИННОМ треке. Расстояние от них до
     предсказанной прямой считается уже существующей `transverse_miss`: она проверена перебором
     13.11 (независимая формула 1.8e-12 м, инвариантность вдоль прямой 8.5e-14 м), так что новой
     арифметики расстояния не появляется — появляется только правило выбора точек.
  3. СУТЬ: в потере `transverse_miss(p_pred, p_true, n_true)` (расстояние от предсказанной точки
     до истинной прямой) заменено на среднее трёх расстояний от точек истинного трека до
     ПРЕДСКАЗАННОЙ прямой. Отличие от прогона 13.11 принципиальное и названо вслух: эта величина
     зависит и от предсказанного направления, то есть служит ещё и угловой потерей. Угловое
     слагаемое при этом остаётся с весом 1 — иначе от `pl`/`pt` отличалась бы не одна строка.
  4. ОТЧЁТНОСТЬ: в val считается та же трёхточечная величина как метрика (`pset_all`).
  5. ОТЧЁТНОСТЬ: в сводку добавлены `miss68`, `dist68`, `pset50` — q68 метрик точки обещан Ивану
     Вячеславовичу в саммари 13.11 («добавлю следующим прогоном»), разрешение Льва 14.11.
  6. ОТЧЁТНОСТЬ: столбцы в шапке журнала.
  7. БУХГАЛТЕРИЯ: `point_mode=anchor_transverse` → `anchor_pointset_k3`. Без этого два прогона не
     отличить по журналу задним числом — урок поля `feat=` (AUDIT_FEATURES.md).

Всё остальное — якорь, масштаб 30 м, вес точки 1, признаки v2.3, четверной бюджет с косинусом,
голова σ с блокированным градиентом, вспомогательная потеря сигнал/шум, фильтр, перенос весов,
зерно — без единого изменения.
"""
import hashlib
import pathlib

SRC = pathlib.Path(__file__).parent / "src_train_dir_pt_tr.py"
DST = pathlib.Path(__file__).parent / "train_dir_tp_k3.py"
SRC_MD5 = "af7b975584f4db5bcf8d78a806738d28"

s = SRC.read_text()
got = hashlib.md5(SRC.read_bytes()).hexdigest()
assert got == SRC_MD5, f"источник не тот: {got} вместо {SRC_MD5}"

EDITS = []


def sub(old, new, n=1):
    EDITS.append((old, new, n))


# --- правка 1: координаты хитов в метрах запоминаются рядом с якорем ----------------------
sub('''    batch.anchor = scatter(batch.x[:, 2:5] * NORM_STD[1:4].to(device), batch.batch, dim=0, reduce="mean")''',
    '''    batch.anchor = scatter(batch.x[:, 2:5] * NORM_STD[1:4].to(device), batch.batch, dim=0, reduce="mean")
    # те же координаты в метрах, по хитам: из них строится участок трека для трёхточечной потери.
    # Берутся здесь по той же причине, что и якорь, — ниже featurize подменяет batch.x признаками.
    batch.xyz_m = batch.x[:, 2:5] * NORM_STD[1:4].to(device)''')

# --- правка 2: три точки на истинном треке ------------------------------------------------
sub('''def fixed_val_set(size, seed=0):''',
    '''def track_points_k3(xyz_m, batch_idx, r0, n, n_graphs):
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


def fixed_val_set(size, seed=0):''')

# --- правка 3: САМА ПОТЕРЯ ----------------------------------------------------------------
sub('''            # Якорь — центр масс хитов, которые видит сеть; голова учит только поправку к нему
            # (параметризация прежняя, чтобы число точки было сравнимо с прогоном 11.11).
            # Потеря — ПОПЕРЕЧНЫЙ ПРОМАХ: расстояние от предсказанной точки до ИСТИННОЙ прямой.
            # Предсказанное направление в неё не входит ВОВСЕ — ни одним членом. Поэтому скидки
            # за перекос угла здесь нет в принципе: повернуть прямую и этим уменьшить потерю
            # невозможно. Это и есть единственное отличие от прогона 11.11.
            tgt = r0_table[split_of(batch)][batch.eid.cpu()].to(outs[-1].device)
            good = ~torch.isnan(tgt[:, 0])
            if good.any():
                p_pred = batch.anchor + outs[-1][:, -3:] * POINT_SCALE
                d = transverse_miss(p_pred[good].double(),
                                    tgt[good].double(), batch.n[good].double())
                loss = loss + a.point_weight * (d / POINT_SCALE).mean()''',
    '''            # Якорь — центр масс хитов, которые видит сеть; голова учит только поправку к нему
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
                loss = loss + a.point_weight * (d / POINT_SCALE).mean()''')

# --- правка 4: трёхточечная величина как метрика в val ------------------------------------
sub('''                    dist_all.append(line_distance(p_pred[good].double(), nd[good].double(),
                                                  tgt[good].double(),
                                                  batch.n[good].double()).cpu().numpy())''',
    '''                    dist_all.append(line_distance(p_pred[good].double(), nd[good].double(),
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
                    disc_all.append((100.0 * (mi - ps) / mi.clamp_min(1e-9)).cpu().numpy())''')

sub('''    miss_all, dist_all = [], []''',
    '''    miss_all, dist_all, pset_all, disc_all = [], [], [], []''')

# --- правка 5: q68 метрик точки и трёхточечная медиана в сводку ----------------------------
sub('''        "miss50": (float(np.median(np.concatenate(miss_all))) if miss_all else float("nan")),
        "miss90": (float(np.percentile(np.concatenate(miss_all), 90)) if miss_all else float("nan")),
        "dist50": (float(np.median(np.concatenate(dist_all))) if dist_all else float("nan")),''',
    '''        "miss50": (float(np.median(np.concatenate(miss_all))) if miss_all else float("nan")),
        "miss68": (float(np.percentile(np.concatenate(miss_all), 68)) if miss_all else float("nan")),
        "miss90": (float(np.percentile(np.concatenate(miss_all), 90)) if miss_all else float("nan")),
        "dist50": (float(np.median(np.concatenate(dist_all))) if dist_all else float("nan")),
        "dist68": (float(np.percentile(np.concatenate(dist_all), 68)) if dist_all else float("nan")),
        # то, что минимизируется этим прогоном: среднее трёх расстояний, медиана по событиям
        "pset50": (float(np.median(np.concatenate(pset_all))) if pset_all else float("nan")),
        # медиана скидки за поворот, проценты: 0 значит «перекос ничего не выгадывает»
        "disc50": (float(np.median(np.concatenate(disc_all))) if disc_all else float("nan")),''')

# --- правка 6: столбцы журнала -------------------------------------------------------------
sub('''                " | Промах50_м | Промах90_м | Между_прямыми50_м\\n")''',
    '''                " | Промах50_м | Промах68_м | Промах90_м | Между_прямыми50_м"
                " | Между_прямыми68_м | Трёхточка50_м | Скидка50_%\\n")''')

sub('''                    + f" | {v['miss50']:.3f} | {v['miss90']:.3f} | {v['dist50']:.3f}")''',
    '''                    + f" | {v['miss50']:.3f} | {v['miss68']:.3f} | {v['miss90']:.3f}"
                    + f" | {v['dist50']:.3f} | {v['dist68']:.3f} | {v['pset50']:.3f}"
                    + f" | {v['disc50']:.2f}")''')

# --- правка 7: метка режима в шапке журнала ------------------------------------------------
sub('point_mode=anchor_transverse ', 'point_mode=anchor_pointset_k3 ')

for old, new, n in EDITS:
    cnt = s.count(old)
    assert cnt == n, f"образец встретился {cnt} раз, ожидалось {n}:\n{old[:200]}"
    s = s.replace(old, new, n)

DST.write_text(s)
print(f"собран {DST.name}: правок {len(EDITS)}, строк {len(s.splitlines())}, "
      f"md5 {hashlib.md5(s.encode()).hexdigest()}")
