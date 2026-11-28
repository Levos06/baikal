#!/usr/bin/env python3
"""Единицы эпох, разделение «косинус против шагов», правила по окну и имитация плато."""
import numpy as np, math

HERE = "/Users/levossadtchi/baikal/2026-11-08_early_stop_criteria"
RUNS = {"tr_s0 (818)": 818, "trb_s0 (1636)": 1636, "trc_s0 (3272)": 3272, "trc_s1 (3272)": 3272}
PATHS = {"tr_s0 (818)": "train_lad_tr_s0.log", "trb_s0 (1636)": "train_lad_trb_s0.log",
         "trc_s0 (3272)": "train_lad_trc_s0.log", "trc_s1 (3272)": "train_lad_trc_s1.log"}
N_TRAIN, EV_PER_EP = 973_357, 200 * 48        # события обучения ката и события в виртуальной эпохе
LR_MAX, LR_MIN = 1e-3, 1e-5

def read(p):
    ep, v, dur = [], [], []
    for line in open(f"{HERE}/logs/{p}"):
        f = [x.strip() for x in line.split("|")]
        if not f or not f[0].isdigit():
            continue
        ep.append(int(f[0])); dur.append(float(f[2].rstrip("s"))); v.append(float(f[6]))
    ep, v, dur = np.array(ep), np.array(v), np.array(dur)
    assert len(ep) == len(set(ep.tolist())) and (np.diff(ep) == 1).all()
    return ep, v, dur

def cos_lr(e, total):
    return LR_MIN + (LR_MAX - LR_MIN) * 0.5 * (1 + math.cos(math.pi * e / total))

print(f"Виртуальная эпоха = {EV_PER_EP} событий; полный проход по обучению ката "
      f"({N_TRAIN:,} событий) = {N_TRAIN/EV_PER_EP:.1f} виртуальных эпох.".replace(",", " "))
print("Значит «10 эпох» Ивана Вячеславовича в настоящих эпохах = "
      f"{10*N_TRAIN/EV_PER_EP:.0f} наших, а «5 эпох» для плато = {5*N_TRAIN/EV_PER_EP:.0f} наших.\n")

data = {}
for tag, p in PATHS.items():
    ep, v, dur = read(p); data[tag] = (ep, v, dur)
    tot = RUNS[tag]
    print(f"{tag}: {len(ep)} эпох = {len(ep)*EV_PER_EP/N_TRAIN:.1f} настоящих, "
          f"{dur.sum()/3600:.1f} ч; лучшая {v.min():.3f}° на эпохе {int(ep[v.argmin()])} "
          f"(темп там {cos_lr(int(ep[v.argmin()]), tot):.2e})")

print("\n--- Косинус против лишних шагов: best-so-far на одной и той же эпохе")
for e in (818, 1636, 2454, 3272):
    row = []
    for tag, (ep, v, dur) in data.items():
        if len(v) >= e:
            row.append(f"{tag.split()[0]}={np.minimum.accumulate(v)[e-1]:.3f}")
    print(f"  эпоха {e:>4}: " + "  ".join(row))

print("\n--- Ранняя остановка, порог улучшения 0 (любое улучшение считается), терпение в эпохах")
for tag in ("trc_s0 (3272)", "trc_s1 (3272)"):
    ep, v, dur = data[tag]; fin = v.min(); h = dur.sum()/3600
    print(f"  {tag}")
    for P in (100, 200, 300, 400, 600, 1014):
        best, wait, stop = v[0], 0, len(v)
        for i in range(1, len(v)):
            if v[i] < best:
                best, wait = v[i], 0
            else:
                wait += 1
                if wait >= P:
                    stop = i + 1; break
        else:
            best = v.min()
        print(f"    P={P:>4} ({P*EV_PER_EP/N_TRAIN:>4.1f} наст.): стоп {stop:>4}, {best:.3f}°, "
              f"проигрыш {best-fin:+.3f}°, экономия {dur[stop:].sum()/3600:>4.1f} ч "
              f"({dur[stop:].sum()/dur.sum()*100:>2.0f} %)")

print("\n--- Правило по окну: среднее последних W против предыдущих W, порог отн. улучшения")
for tag in ("trc_s0 (3272)", "trc_s1 (3272)"):
    ep, v, dur = data[tag]; fin = v.min()
    print(f"  {tag}")
    for W in (50, 100, 200):
        for rel in (0.005, 0.01, 0.02):
            stop = len(v)
            for i in range(2 * W, len(v)):
                a, b = v[i-2*W:i-W].mean(), v[i-W:i].mean()
                if (a - b) / a < rel:
                    stop = i; break
            best = v[:stop].min()
            print(f"    W={W:>3} δ={rel*100:>3.1f}%: стоп {stop:>4}, {best:.3f}°, "
                  f"проигрыш {best-fin:+.3f}°, экономия {dur[stop:].sum()/3600:>4.1f} ч")

print("\n--- Плато по темпу: сколько раз сработало бы деление темпа (терпение в эпохах)")
for tag in ("trc_s0 (3272)",):
    ep, v, dur = data[tag]
    for P in (5, 20, 50, 101, 200, 300):
        best, wait, cuts, first = v[0], 0, 0, None
        for i in range(1, len(v)):
            if v[i] < best:
                best, wait = v[i], 0
            else:
                wait += 1
                if wait >= P:
                    cuts += 1; wait = 0
                    if first is None:
                        first = i + 1
        print(f"    терпение {P:>4}: срабатываний {cuts:>3}, первое на эпохе {first}; "
              f"темп после них при делителе 3 = {LR_MAX/3**cuts:.1e}, при 10 = {LR_MAX/10**cuts:.1e}")
