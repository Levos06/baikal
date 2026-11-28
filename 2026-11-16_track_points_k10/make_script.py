#!/usr/bin/env python3
"""Сборка train_dir_tp_k10.py из ПОБИТОВОЙ копии идущего скрипта трёхточки (14.11).

Заказ Льва 16.11: «запусти ещё прогон аналогичный трёхточке, но с 10 точками». База — именно
train_dir_tp_k3.py (md5 365fd90e293bd666e07a8f53ba4eb49e), чтобы сравнение с tp_tr_s0 = 1.083° /
0.935 м было парным: отличается ровно число точек.

Содержательная перемена ОДНА — правило расстановки точек. Вместо трёх особых положений
(конец, середина, конец) берётся K равноотстоящих по участку хитов. При K = 3 новая формула даёт
в точности старые три точки — это проверяется тестом, а не утверждается.

Каждая замена утверждается: если источник изменится, сборка упадёт, а не соберёт тихо не то.
"""
import hashlib, sys

SRC, DST = "src_train_dir_tp_k3.py", "train_dir_tp_k10.py"
src = open(SRC).read()
print("md5 источника:", hashlib.md5(src.encode()).hexdigest())

EDITS = []

# ---- 1. число точек: единственная содержательная правка -------------------------------------
EDITS.append((
    '''def track_points_k3(xyz_m, batch_idx, r0, n, n_graphs):
    """Три точки на ИСТИННОМ треке (r0, n): концы участка, который высвечивают хиты события, и
    середина. Возвращает (E, 3, 3) — по событию три точки по три координаты, метры.''',
    '''K_POINTS = 10


def track_points_k10(xyz_m, batch_idx, r0, n, n_graphs):
    """K_POINTS = 10 равноотстоящих точек на ИСТИННОМ треке (r0, n), от одного конца участка,
    который высвечивают хиты события, до другого. Возвращает (E, K, 3), метры.

    Обобщение правила трёхточки 14.11: там стояли s_min, середина, s_max — то есть ровно три
    равноотстоящие точки. Здесь их десять, формула та же с K узлами, и при K = 3 она даёт в
    точности прежние три (проверка 7 в test_pointset10.py). Крайние точки по-прежнему ровно на
    концах участка хитов, то есть диапазон не меняется — меняется только густота.'''))

EDITS.append((
    '''    ss = torch.stack([s_min, 0.5 * (s_min + s_max), s_max], dim=1)       # (E,3)
    return r0.unsqueeze(1) + ss.unsqueeze(2) * nh.unsqueeze(1)           # (E,3,3)''',
    '''    t = torch.linspace(0.0, 1.0, K_POINTS, device=s_min.device, dtype=s_min.dtype)
    ss = s_min.unsqueeze(1) + (s_max - s_min).unsqueeze(1) * t.unsqueeze(0)   # (E,K)
    return r0.unsqueeze(1) + ss.unsqueeze(2) * nh.unsqueeze(1)           # (E,K,3)'''))

# ---- 2. места вызова ------------------------------------------------------------------------
EDITS.append((
    '''                    pts = track_points_k3(batch.xyz_m.double(), batch.batch, tgt.double(),
                                          batch.n.double(), outs[-1].size(0))''',
    '''                    pts = track_points_k10(batch.xyz_m.double(), batch.batch, tgt.double(),
                                           batch.n.double(), outs[-1].size(0))'''))
EDITS.append((
    '''                pts = track_points_k3(batch.xyz_m.double(), batch.batch, tgt.double(),
                                      batch.n.double(), outs[-1].size(0))''',
    '''                pts = track_points_k10(batch.xyz_m.double(), batch.batch, tgt.double(),
                                       batch.n.double(), outs[-1].size(0))'''))

# ---- 3. отчётность: как прогон называет себя в журнале ---------------------------------------
EDITS.append((
    'f"point_mode=anchor_pointset_k3 sig_block={a.sig_block} sig_w={a.sig_w} "',
    'f"point_mode=anchor_pointset_k10 sig_block={a.sig_block} sig_w={a.sig_w} "'))
EDITS.append((
    '" | Между_прямыми68_м | Трёхточка50_м | Скидка50_%\\n"',
    '" | Между_прямыми68_м | Десятиточка50_м | Скидка50_%\\n"'))

# ---- 4. шапка файла --------------------------------------------------------------------------
EDITS.append((
    '"""Направление на признаках v2.3, обучение по кат-шардам (2026-10-28_input_v23).',
    '"""Направление v2.3: потеря точки — среднее расстояние от ДЕСЯТИ точек истинного трека до\nпредсказанной прямой (заказ Льва 16.11, обобщение трёхточки 14.11).\n\nНаправление на признаках v2.3, обучение по кат-шардам (2026-10-28_input_v23).'))

out = src
for i, (old, new) in enumerate(EDITS, 1):
    n = out.count(old)
    if n != 1:
        sys.exit(f"ЗАМЕНА {i}: найдено {n} вхождений, нужно ровно одно:\n{old[:160]}")
    out = out.replace(old, new)
assert "track_points_k3" not in out, "остался старый вызов track_points_k3"
open(DST, "w").write(out)
print(f"замен сделано: {len(EDITS)}")
print("md5 результата:", hashlib.md5(out.encode()).hexdigest())
