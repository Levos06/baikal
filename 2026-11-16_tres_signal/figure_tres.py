#!/usr/bin/env python3
"""Две панели: на каких масштабах живёт t_res у трёх классов хитов и где он предсказуем.

Слева гистограмма по log10|t_res| (плотность на декаду), иначе широкое шумовое распределение
на линейной плотности выглядит нулевым и картинка врёт.
"""
import sys
sys.path.insert(0, "/Users/levossadtchi/baikal/scripts")
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import baikal_style as bs

d = np.load("tres_val.npz")
tres, lab = d["tres"], d["lab"]
groups = [("черенковские трековые", lab < 0, bs.PALETTE[0]),
          ("каскадные",             lab > 0, bs.PALETTE[3]),
          ("шумовые",               lab == 0, bs.PALETTE[2])]
r2 = {"черенковские трековые": (0.024, 0.028), "каскадные": (0.064, 0.242), "шумовые": (0.898, 0.935)}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.8))
bs.setup(ax1, fig); bs.setup(ax2)

bins = np.linspace(-2, 4, 73)
for name, m, c in groups:
    v = np.log10(np.clip(np.abs(tres[m]), 1e-2, None))
    ax1.hist(v, bins=bins, density=True, histtype="step", lw=2.2, color=c,
             label=f"{name} — {100*m.mean():.0f} % хитов")
ax1.set_xticks(range(-2, 5))
ax1.set_xticklabels(["0.01", "0.1", "1", "10", "100", "1000", "10000"])
ax1.set_xlabel("|t_res|, нс  (логарифмическая ось)")
ax1.set_ylabel("плотность на декаду")
ax1.set_ylim(0, 1.95)
ax1.set_title("Три класса хитов живут на разных масштабах", color=bs.INK, loc="left", pad=10)
ax1.legend(frameon=False, fontsize=10, loc="upper left", bbox_to_anchor=(0.0, 1.0))
ax1.text(1.05, 1.15, "у трековых хитов t_res практически ноль;\nхвост задержек — у каскадных;\nшум сидит на сотнях и тысячах нс",
         fontsize=9.5, color=bs.MUTED, va="top")

ypos, h = np.arange(3)[::-1], 0.33
for i, (name, m, c) in enumerate(groups):
    a, b = r2[name]
    ax2.barh(ypos[i] + h/1.85, a, height=h, color=bs.GRID, edgecolor=bs.AXIS, lw=0.8,
             label="по одному хиту" if i == 0 else None)
    ax2.barh(ypos[i] - h/1.85, b, height=h, color=c, edgecolor="none",
             label="хит с окружением" if i == 0 else None)
    ax2.text(a + 0.015, ypos[i] + h/1.85, f"{a:.2f}", va="center", fontsize=10, color=bs.INK2)
    ax2.text(b + 0.015, ypos[i] - h/1.85, f"{b:.2f}", va="center", fontsize=10, color=bs.INK)
ax2.set_yticks(ypos); ax2.set_yticklabels([g[0] for g in groups])
ax2.set_xlim(0, 1.18); ax2.set_ylim(-0.75, 2.75)
ax2.set_xlabel("R² предсказания t_res на отложенных событиях")
ax2.grid(axis="y", lw=0); ax2.grid(axis="x", color=bs.GRID, lw=0.8)
ax2.set_title("Где задача требует всего события", color=bs.INK, loc="left", pad=10)
ax2.legend(frameon=False, fontsize=9.5, loc="lower right", ncol=1)
ax2.text(0.015, ypos[1] + 0.42, "разрыв 0.18 — единственное место, где одного хита мало",
         fontsize=9.5, color=bs.MUTED, va="bottom")
ax2.text(0.015, ypos[2] + 0.46, "у шума одного хита хватает: короткий путь «скопируй время»",
         fontsize=9.5, color=bs.MUTED, va="bottom")
fig.tight_layout()
fig.savefig("tres_signal.png", dpi=170, facecolor=bs.SURFACE)
print("сохранено")
