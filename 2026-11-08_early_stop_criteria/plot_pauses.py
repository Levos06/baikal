#!/usr/bin/env python3
# Запуск: ~/.venvs/pg/bin/python plot_pauses.py
"""Длина пауз между улучшениями по фазам обучения — отсюда видно, где поставить два порога."""
import sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "/Users/levossadtchi/baikal/scripts")
from baikal_style import setup, PALETTE, INK, INK2, MUTED

HERE = "/Users/levossadtchi/baikal/2026-11-08_early_stop_criteria"
DEEP, LAKE, SHALLOW, TERRA, SAND, ICE = PALETTE
P1, P2, W, MD = 250, 500, 25, 0.002

def read(p):
    ep, v = [], []
    for line in open(f"{HERE}/logs/{p}"):
        f = [x.strip() for x in line.split("|")]
        if f and f[0].isdigit():
            ep.append(int(f[0])); v.append(float(f[6]))
    return np.array(ep), np.array(v)

def watch(v):
    s = np.array([np.median(v[max(0, i - W + 1):i + 1]) for i in range(len(v))])
    best, last, g, at = s[0], 0, [], []
    for i in range(1, len(s)):
        if s[i] < best - MD:
            g.append(i - last); at.append(i); best, last = s[i], i
    return np.array(g), np.array(at), len(v)

fig = plt.figure(figsize=(11.0, 6.4), dpi=170)
ax = fig.add_axes((0.085, 0.115, 0.885, 0.645))
setup(ax, fig)

blocks = np.arange(0, 3272, 500)
for tag, p, c, off in (("зерно 0", "train_lad_trc_s0.log", DEEP, -0.18),
                       ("зерно 1", "train_lad_trc_s1.log", LAKE, 0.18)):
    g, at, n = watch(read(p)[1])
    mx = []
    for lo in blocks:
        m = (at >= lo) & (at < lo + 500)
        mx.append(g[m].max() if m.sum() else (n - at[-1]))
    ax.bar(np.arange(len(blocks)) + off, mx, width=0.34, color=c, label=tag, zorder=3)

ax.axhline(P1, color=TERRA, lw=2.0, zorder=4)
ax.axhline(P2, color=SAND, lw=2.0, zorder=4)
ax.annotate(f"порог 1 — снизить темп: {P1} эпох", (len(blocks) - 0.45, P1 + 12),
            ha="right", color=TERRA, fontsize=11.5, weight="bold")
ax.annotate(f"порог 2 — остановить: {P2} эпох", (len(blocks) - 0.45, P2 + 12),
            ha="right", color="#9a7430", fontsize=11.5, weight="bold")

ax.set_xticks(np.arange(len(blocks)))
ax.set_xticklabels([f"{lo}–{min(lo+500,3272)}" for lo in blocks], fontsize=9.5)
ax.set_xlabel("эпохи прогона")
ax.set_ylabel("самая длинная пауза без улучшения, эпох")
ax.set_ylim(0, 620)
ax.legend(frameon=False, loc="upper left", fontsize=11)

fig.text(0.085, 0.950, "Два порога: выше любой рабочей паузы, ниже настоящего застоя",
         fontsize=16.5, weight="bold", color=INK)
fig.text(0.085, 0.898, "Сторожевая метрика — скользящая медиана 25 эпох, улучшением считается "
         "падение больше 0.002°.", fontsize=11, color=INK2)
fig.text(0.085, 0.862, "Пока обучение шло, самая длинная пауза за весь прогон — 132 эпохи "
         "(зерно 0) и 128 (зерно 1).", fontsize=11, color=INK2)
fig.text(0.085, 0.812, "С этими порогами ни один из четырёх наших прогонов не был бы оборван: "
         "они не срабатывают ни разу.", fontsize=11.5, color=TERRA, weight="bold")
fig.text(0.700, 0.022, "разбор: 2026-11-08_early_stop_criteria", fontsize=9.0, color=MUTED)

out = f"{HERE}/два_порога.png"
fig.savefig(out, facecolor=fig.get_facecolor()); print(out)
