# -*- coding: utf-8 -*-
"""Две картинки по дампу ступени 4: ошибка от длины трека и кривая отбора по σ.

Обе — ответ на пункт 8 поручения 23.10, обе в палитре проекта (hex руками не пишутся).
Запуск из папки эксперимента: python3 plot_breakdown.py
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Модуль стиля проекта лежит в ~/baikal/scripts локально и копией рядом со скриптом на кластере
# (рисуется там, где лежат данные, — как и остальные графики проекта).
import os
for cand in (os.path.dirname(os.path.abspath(__file__)),
             os.path.expanduser("~/baikal/scripts"),
             os.path.expanduser("~/experiments")):
    if os.path.exists(os.path.join(cand, "baikal_style.py")):
        sys.path.insert(0, cand)
        break
else:
    raise SystemExit("не найден baikal_style.py — скопировать модуль стиля рядом со скриптом")
import baikal_style as S

d = np.load("breakdown_lad_tr_s0.npz")
err, lng, typ, ls2 = d["err"], d["length"], d["typ"], d["logs2"]

# ---------- 1. ошибка от длины трека ----------
edges = [50, 100, 150, 200, 250, 300, 1e9]
labels = ["50–100", "100–150", "150–200", "200–250", "250–300", "> 300"]
xs = np.arange(len(labels))

fig, ax = plt.subplots(figsize=(7.6, 4.4))
S.setup(ax, fig)
series = [("все события", None, S.MAIN, "o", 2.4),
          ("nuatm", 0, S.ACCENT, "s", 1.8),
          ("nue2", 1, S.THIRD, "^", 1.8)]
for name, t, color, marker, lw in series:
    med, lo, hi = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (lng >= a) & (lng < b)
        if t is not None:
            m &= typ == t
        v = err[m]
        med.append(np.median(v) if len(v) >= 10 else np.nan)
        lo.append(np.nan)
        hi.append(np.quantile(v, 0.68) if len(v) >= 10 else np.nan)
    ax.plot(xs, med, color=color, lw=lw, marker=marker, ms=6, label=name, zorder=3)
    if t is None:
        ax.fill_between(xs, med, hi, color=S.PALETTE[5], alpha=0.75, lw=0, zorder=1,
                        label="все события: от медианы до 68 %")
        ax.set_ylim(0, 10.4)
    med = np.array(med)
    for i in (0, len(xs) - 1):
        if np.isfinite(med[i]):
            ax.annotate(f"{med[i]:.2f}°", (xs[i], med[i]), textcoords="offset points",
                        xytext=(6 if i == 0 else -6, 9 if t is None else -14),
                        ha="left" if i == 0 else "right", color=color, fontsize=9)

ax.set_xticks(xs)
ax.set_xticklabels(labels)
ax.set_xlabel("длина трека: макс. расстояние между сигнальными ОМ, м")
ax.set_ylabel("медианная угловая ошибка, °")
ax.set_title("Ошибка от длины трека: разрыв девятикратный\n"
             "ступень 4 лестницы, 4800 событий val",
             color=S.INK, fontsize=12, loc="left")
ax.set_xlim(-0.45, len(xs) - 0.55)
ax.legend(frameon=False, labelcolor=S.INK2, fontsize=9)
fig.tight_layout()
fig.savefig("ошибка_от_длины_трека.png", dpi=180, facecolor=fig.get_facecolor())
print("ошибка_от_длины_трека.png")

# ---------- 2. кривая отбора по σ ----------
order = np.argsort(ls2)
fr = np.array([1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05])
med, q90, mx = [], [], []
for f in fr:
    v = err[order[:max(int(round(f * len(err))), 1)]]
    med.append(np.median(v))
    q90.append(np.quantile(v, 0.9))
    mx.append(v.max())

fig, ax = plt.subplots(figsize=(7.6, 4.4))
S.setup(ax, fig)
ax.set_yscale("log")
for name, v, color, marker in (("максимальная", mx, S.ACCENT, "s"),
                               ("90 % событий", q90, S.THIRD, "^"),
                               ("медианная", med, S.MAIN, "o")):
    ax.plot(fr, v, color=color, lw=2.2, marker=marker, ms=6, label=name, zorder=3)
ax.annotate(f"{mx[0]:.0f}°", (fr[0], mx[0]), textcoords="offset points", xytext=(10, -3),
            ha="left", color=S.ACCENT, fontsize=9)
ax.annotate(f"{mx[3]:.1f}° — выброс 30 % самых неуверенных\nснимает все катастрофические ошибки",
            (fr[3], mx[3]), textcoords="offset points", xytext=(14, -34), ha="left",
            color=S.ACCENT, fontsize=9)
ax.annotate(f"{med[0]:.2f}°", (fr[0], med[0]), textcoords="offset points", xytext=(10, 6),
            ha="left", color=S.MAIN, fontsize=9)
ax.annotate(f"{med[-1]:.2f}°", (fr[-1], med[-1]), textcoords="offset points", xytext=(6, -4),
            ha="left", color=S.MAIN, fontsize=9)
ax.invert_xaxis()
ax.set_xlabel("доля оставленных событий (порог σ от ∞ к 0 — отбор ужесточается вправо)")
ax.set_ylabel("угловая ошибка, ° (логарифм)")
ax.grid(axis="y", which="both", color=S.GRID, lw=0.8)
ax.set_title("Отбор по σ: медиана впятеро ниже, максимум — в девять раз\n"
             "ступень 4 лестницы, 4800 событий val",
             color=S.INK, fontsize=12, loc="left")
ax.legend(frameon=False, labelcolor=S.INK2, fontsize=9, title="ошибка", title_fontsize=9)
fig.tight_layout()
fig.savefig("отбор_по_сигме.png", dpi=180, facecolor=fig.get_facecolor())
print("отбор_по_сигме.png")
