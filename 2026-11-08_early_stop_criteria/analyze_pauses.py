#!/usr/bin/env python3
"""Паузы между улучшениями — по фазам обучения и на сглаженной кривой.
Отсюда берутся два порога: терпение до снижения темпа и терпение до остановки."""
import numpy as np

HERE = "/Users/levossadtchi/baikal/2026-11-08_early_stop_criteria"
LOGS = {"trc_s0": "train_lad_trc_s0.log", "trc_s1": "train_lad_trc_s1.log",
        "trb_s0": "train_lad_trb_s0.log", "tr_s0": "train_lad_tr_s0.log"}

def read(p):
    ep, v = [], []
    for line in open(f"{HERE}/logs/{p}"):
        f = [x.strip() for x in line.split("|")]
        if f and f[0].isdigit():
            ep.append(int(f[0])); v.append(float(f[6]))
    ep, v = np.array(ep), np.array(v)
    assert len(ep) == len(set(ep.tolist())) and (np.diff(ep) == 1).all()
    return ep, v

def smooth(v, w):
    """Скользящая медиана по w эпохам — то, на что должен смотреть сторож темпа."""
    out = np.empty_like(v)
    for i in range(len(v)):
        out[i] = np.median(v[max(0, i - w + 1):i + 1])
    return out

def gaps(v, min_delta=0.0):
    """Длины пауз между улучшениями лучшего значения и величины самих улучшений."""
    best, last, g, amp, at = v[0], 0, [], [], []
    for i in range(1, len(v)):
        if v[i] < best - min_delta:
            g.append(i - last); amp.append(best - v[i]); at.append(i)
            best, last = v[i], i
    return np.array(g), np.array(amp), np.array(at)

print("ПАУЗЫ ПО ФАЗАМ ОБУЧЕНИЯ (сырая метрика, улучшением считается любое падение)\n")
for tag in ("trc_s0", "trc_s1"):
    ep, v = read(LOGS[tag]); n = len(v)
    g, amp, at = gaps(v)
    print(f"{tag}: улучшений {len(g)}, из них мельче 0.005° — {(amp < 0.005).sum()} "
          f"({(amp<0.005).mean()*100:.0f} %), мельче 0.010° — {(amp < 0.010).sum()}")
    print(f"  {'блок эпох':>12} | {'улучш.':>6} {'медиана':>8} {'90 %':>6} {'макс':>6} | "
          f"{'суммарно дал':>12}")
    for lo in range(0, n, 500):
        hi = min(lo + 500, n)
        m = (at >= lo) & (at < hi)
        if m.sum() == 0:
            print(f"  {f'{lo}–{hi}':>12} | {0:>6} {'—':>8} {'—':>6} {'—':>6} | {0.0:>11.3f}°")
            continue
        print(f"  {f'{lo}–{hi}':>12} | {m.sum():>6} {np.median(g[m]):>8.0f} "
              f"{np.quantile(g[m],0.9):>6.0f} {g[m].max():>6} | {amp[m].sum():>11.3f}°")

print("\nТО ЖЕ НА СГЛАЖЕННОЙ КРИВОЙ (скользящая медиана 25 эпох) И С ПОРОГОМ ПО ВЕЛИЧИНЕ\n")
for tag in ("trc_s0", "trc_s1"):
    ep, v = read(LOGS[tag]); s = smooth(v, 25)
    for name, arr in (("сырая", v), ("сглаж.25", s)):
        for md in (0.0, 0.002, 0.005):
            g, amp, at = gaps(arr, md)
            half = at < len(v) // 2
            print(f"  {tag} {name:>9} порог {md:.3f}°: улучшений {len(g):>3}, "
                  f"макс пауза {g.max():>4} (в первой половине {g[half].max() if half.sum() else 0:>4}), "
                  f"90 % пауз ≤ {np.quantile(g,0.9):>4.0f}")

print("\nСКОЛЬКО ЭПОХ ПОСЛЕ ПОСЛЕДНЕГО УЛУЧШЕНИЯ ОСТАЛОСЬ НЕИСПОЛЬЗОВАННЫМИ")
for tag in ("tr_s0", "trb_s0", "trc_s0", "trc_s1"):
    ep, v = read(LOGS[tag])
    bi = int(v.argmin())
    print(f"  {tag}: лучшая эпоха {bi+1} из {len(v)} — хвост {len(v)-bi-1} эпох "
          f"({(len(v)-bi-1)/len(v)*100:.0f} % бюджета) не дал ничего")
