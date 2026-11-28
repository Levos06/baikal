#!/usr/bin/env python3
# Запуск: ~/.venvs/pg/bin/python plot_budget_curves.py
"""Три бюджета одного рецепта: видно, что определяет позднее улучшение — расписание темпа."""
import sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "/Users/levossadtchi/baikal/scripts")
from baikal_style import setup, PALETTE, INK, INK2, MUTED

HERE = "/Users/levossadtchi/baikal/2026-11-08_early_stop_criteria"
DEEP, LAKE, SHALLOW, TERRA, SAND, ICE = PALETTE
RUNS = [("train_lad_tr_s0.log",  818, "818 эпох",  SHALLOW),
        ("train_lad_trb_s0.log", 1636, "1636 эпох", LAKE),
        ("train_lad_trc_s0.log", 3272, "3272 эпохи", DEEP)]

def read(p):
    ep, v = [], []
    for line in open(f"{HERE}/logs/{p}"):
        f = [x.strip() for x in line.split("|")]
        if f and f[0].isdigit():
            ep.append(int(f[0])); v.append(float(f[6]))
    return np.array(ep), np.minimum.accumulate(np.array(v))

fig = plt.figure(figsize=(11.0, 6.2), dpi=170)
ax = fig.add_axes((0.085, 0.105, 0.885, 0.655))
setup(ax, fig)

for p, tot, lbl, c in RUNS:
    ep, run = read(p)
    ax.plot(ep, run, "-", color=c, lw=2.2, zorder=3)
    ax.plot([ep[-1]], [run[-1]], "o", color=c, ms=7.0, zorder=4,
            markeredgecolor="white", markeredgewidth=1.4)
    dy = 12 if tot == 3272 else -17
    ax.annotate(f"{lbl}: {run[-1]:.3f}°", (ep[-1], run[-1]), xytext=(-8, dy),
                textcoords="offset points", ha="right", color=c, fontsize=11, weight="bold")

# две вертикали, где сравниваем «на одной эпохе»
for e in (818, 1636):
    ax.axvline(e, color=MUTED, lw=0.9, ls=":", zorder=1)

ax.set_xlabel("виртуальная эпоха (200 батчей по 48 событий; полный проход = 101 эпоха)")
ax.set_ylabel("лучшая медиана по направлению, °")
ax.set_xlim(0, 3420); ax.set_ylim(1.1, 2.9)

ax.annotate("на эпохе 818:  1.428  против  1.516  против  1.580\n"
            "на эпохе 1636:          1.276  против  1.362",
            (1700, 2.45), color=INK2, fontsize=11)
ax.annotate("короткий прогон с ДОКОНЧЕННЫМ косинусом\nобгоняет длинный на той же эпохе",
            (1700, 2.15), color=TERRA, fontsize=11.5, weight="bold")

fig.text(0.085, 0.950, "Позднее улучшение даёт расписание темпа, а не лишние шаги",
         fontsize=16.5, weight="bold", color=INK)
fig.text(0.085, 0.898, "Один рецепт (перенос, вспомогательная потеря, голова σ), зерно 0, три бюджета.",
         fontsize=11, color=INK2)
fig.text(0.085, 0.862, "У каждого свой косинус 1e-3 → 1e-5, растянутый на весь его бюджет.",
         fontsize=11, color=INK2)
fig.text(0.085, 0.812, "Ранняя остановка тут бессмысленна: кривая падает до конца, потому что падает темп.",
         fontsize=11.5, color=TERRA, weight="bold")
fig.text(0.700, 0.020, "разбор: 2026-11-08_early_stop_criteria", fontsize=9.0, color=MUTED)

out = f"{HERE}/три_бюджета_косинус.png"
fig.savefig(out, facecolor=fig.get_facecolor())
print(out)
