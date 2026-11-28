#!/usr/bin/env python3
"""Сборка `train_dir_pt_tr.py` правкой по месту копии идущего скрипта, с проверкой каждой замены.

Зачем так. Заказ Льва 13.11.2026: «аналог прогона сети направление плюс точка с ЕДИНСТВЕННЫМ
изменением: честная потеря точки — расстояние от точки до прямой». Значит основа — ровно тот
скрипт, что считает сейчас (`2026-11-11_point_linedist/train_dir_pt_ld.py`, md5
9897636974bb5753ac3a6501f3a09bee), он лежит рядом как `src_train_dir_pt_ld.py`; закрытый
эксперимент не правится, флаг-переключатель «старое/новое» в один файл не вводится (CLAUDE.md).

Правок две, и обе названы честно:
  1. СУТЬ: в потере `line_distance(p_pred, n_pred, p_true, n_true)` заменено на
     `transverse_miss(p_pred, p_true, n_true)` — расстояние от предсказанной точки до ИСТИННОЙ
     прямой. Предсказанное направление в эту величину не входит вовсе, поэтому повернуть угол
     ради уменьшения потери нельзя. Функция `transverse_miss` уже есть в исходнике: ею в нём
     считается метрика «промах», так что новой арифметики не появляется — метрика становится целью.
  2. БУХГАЛТЕРИЯ: в шапке журнала `point_mode=anchor_linedist` → `anchor_transverse`. Без этого
     два прогона не отличить по журналу задним числом — урок поля `feat=` (AUDIT_FEATURES.md).

Всё остальное — якорь, масштаб 30 м, вес 1, признаки v2.3, четверной бюджет с косинусом, голова σ
с блокированным градиентом, фильтр, перенос весов, зерно — без единого изменения.
"""
import hashlib
import pathlib

SRC = pathlib.Path(__file__).parent / "src_train_dir_pt_ld.py"
DST = pathlib.Path(__file__).parent / "train_dir_pt_tr.py"
SRC_MD5 = "9897636974bb5753ac3a6501f3a09bee"

s = SRC.read_text()
got = hashlib.md5(SRC.read_bytes()).hexdigest()
assert got == SRC_MD5, f"источник не тот: {got} вместо {SRC_MD5}"

EDITS = []


def sub(old, new, n=1):
    EDITS.append((old, new, n))


# --- правка 1: сама потеря ---------------------------------------------------------------
sub('''            # Якорь — центр масс хитов, которые видит сеть; голова учит только поправку к нему
            # (параметризация та же, что у ступеней 7 и 10, чтобы число точки было с ними сравнимо).
            # Потеря — РАССТОЯНИЕ МЕЖДУ ПРЯМЫМИ: своей (точка плюс ПРЕДСКАЗАННОЕ направление) и
            # настоящей. Этим она, в отличие от поперечного промаха, связывает точку с углом —
            # ровно та связь, цену которой прогон и должен назвать.
            tgt = r0_table[split_of(batch)][batch.eid.cpu()].to(outs[-1].device)
            good = ~torch.isnan(tgt[:, 0])
            if good.any():
                p_pred = batch.anchor + outs[-1][:, -3:] * POINT_SCALE
                nd = F.normalize(outs[-1][:, :3], dim=1)
                d = line_distance(p_pred[good].double(), nd[good].double(),
                                  tgt[good].double(), batch.n[good].double())
                loss = loss + a.point_weight * (d / POINT_SCALE).mean()''',
    '''            # Якорь — центр масс хитов, которые видит сеть; голова учит только поправку к нему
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
                loss = loss + a.point_weight * (d / POINT_SCALE).mean()''')

# --- правка 2: метка режима в шапке журнала ----------------------------------------------
sub('point_mode=anchor_linedist ', 'point_mode=anchor_transverse ')

for old, new, n in EDITS:
    cnt = s.count(old)
    assert cnt == n, f"образец встретился {cnt} раз, ожидалось {n}:\n{old[:200]}"
    s = s.replace(old, new, n)

DST.write_text(s)
print(f"собран {DST.name}: правок {len(EDITS)}, строк {len(s.splitlines())}, "
      f"md5 {hashlib.md5(s.encode()).hexdigest()}")
