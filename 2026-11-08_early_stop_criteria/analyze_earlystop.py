#!/usr/bin/env python3
"""Разбор логов долгого прогона под критерии ранней остановки. Логи только читаются."""
import numpy as np, sys

HERE = "/Users/levossadtchi/baikal/2026-11-08_early_stop_criteria"
LOGS = {"s0": f"{HERE}/logs/train_lad_trc_s0.log", "s1": f"{HERE}/logs/train_lad_trc_s1.log"}

def read(path):
    ep, vmed, dur = [], [], []
    for line in open(path):
        if line.startswith("#") or line.startswith("Epoch"):
            continue
        f = [x.strip() for x in line.split("|")]
        if not f or not f[0].isdigit():
            continue
        ep.append(int(f[0])); dur.append(float(f[2].rstrip("s"))); vmed.append(float(f[6]))
    ep, vmed, dur = np.array(ep), np.array(vmed), np.array(dur)
    assert len(ep) == len(set(ep.tolist())), "эпохи повторяются — перезапуск, журнал негоден"
    assert (np.diff(ep) == 1).all(), "в эпохах дыра"
    return ep, vmed, dur

def early_stop(vmed, patience, rel):
    """Классическая ранняя остановка: улучшением считается падение best более чем на rel (доля)."""
    best, best_i, wait = vmed[0], 0, 0
    for i in range(1, len(vmed)):
        if vmed[i] < best * (1.0 - rel):
            best, best_i, wait = vmed[i], i, 0
        else:
            wait += 1
            if wait >= patience:
                return i + 1, best, best_i + 1   # эпоха остановки (1-based), лучшая метрика, её эпоха
    return len(vmed), best, best_i + 1

for tag, path in LOGS.items():
    ep, v, dur = read(path)
    n = len(ep); h = dur.sum() / 3600
    fin_best = v.min(); fin_ep = int(ep[v.argmin()])
    print(f"\n{'='*78}\n{tag}: {n} эпох, {h:.1f} ч, {dur.mean():.1f} с/эпоха; "
          f"лучшая {fin_best:.3f}° на эпохе {fin_ep}; последняя {v[-1]:.3f}°")

    # 1. шум метрики
    for w, lbl in ((300, "последние 300"), (1000, "последние 1000")):
        d = np.diff(v[-w:]); print(f"  шум V_Med, {lbl}: σ(Δ)={d.std():.4f}°, "
                                   f"медиана |Δ|={np.median(np.abs(d)):.4f}°, макс |Δ|={np.abs(d).max():.4f}°")
    # 2. доучивание к концу
    run = np.minimum.accumulate(v)
    for frac in (0.5, 0.75, 0.9):
        k = int(n * frac)
        print(f"  от эпохи {k} до конца best улучшился на {run[k-1]-run[-1]:.3f}° "
              f"({run[k-1]:.3f} -> {run[-1]:.3f})")
    # 3. когда вошли в полосу δ от финала
    for dlt in (0.01, 0.02, 0.05, 0.10):
        idx = np.argmax(run <= fin_best + dlt) + 1
        print(f"  в полосу +{dlt:.2f}° от финала вошли на эпохе {idx} "
              f"({idx/n*100:.0f}% бюджета, {dur[:idx].sum()/3600:.1f} ч)")
    # 4. сетка правил
    print(f"  {'P':>4} {'δ,%':>5} | {'стоп':>5} {'метрика':>8} {'проигрыш':>9} {'экономия':>9}")
    for P in (10, 20, 50, 100, 200):
        for rel in (0.0, 0.01, 0.02, 0.05):
            si, best, bi = early_stop(v, P, rel)
            loss = best - fin_best; saved = dur[si:].sum() / 3600
            mark = " ГОДНО" if (loss <= 0.03 and saved / h >= 0.20) else ""
            print(f"  {P:>4} {rel*100:>5.0f} | {si:>5} {best:>8.3f} {loss:>+9.3f} "
                  f"{saved:>7.1f} ч{mark}")
    # 5. плато: длины серий без нового best
    gaps, last = [], 0
    for i in range(1, n):
        if v[i] < run[i-1]:
            gaps.append(i - last); last = i
    gaps = np.array(gaps)
    print(f"  серий без нового best: {len(gaps)}; медиана {np.median(gaps):.0f} эпох, "
          f"90-я квантиль {np.quantile(gaps,0.9):.0f}, максимум {gaps.max()} эпох")
    for thr in (5, 10, 20, 50):
        print(f"    серий длиннее {thr} эпох: {(gaps>thr).sum()} "
              f"(первая на эпохе {int(np.argmax(np.cumsum(gaps)>thr)) and 0 or 0})")
