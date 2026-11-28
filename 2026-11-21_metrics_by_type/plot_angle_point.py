# -*- coding: utf-8 -*-
# Карта «угол × промах» для шести сетей недели: одна точка = одна сеть, стрелки = путь улучшений.
# Сети без головы точки — горизонтальные полосы-ориентиры (промаха у них нет).
# Стиль — палитра «Сумерки над водой» (scripts/baikal_style.py). Числа — медианы val
# на лучшей эпохе (2026-11-21_metrics_by_type), разрез по типам на картинке не показан.
import os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.expanduser("~/baikal/scripts"))
from baikal_style import PALETTE, INK, INK2, MUTED, GRID, AXIS, SURFACE

DEEP, LAKE, SHALLOW, EMBER, SAND, ICE = PALETTE

# (имя, промах, угол, цвет, маркер)
PTS = [
    ("между\nпрямыми",      0.906, 1.482, SHALLOW, "o"),
    ("поперечный\nпромах",  0.744, 1.258, LAKE,    "o"),
    ("три\nточки",          0.933, 1.067, DEEP,    "o"),
    ("три точки\n+ t_res",  0.880, 1.003, DEEP,    "*"),
]
CTRL_LO, CTRL_HI = 1.187, 1.192   # контроль без головы точки, два зерна
TRES = 1.137                      # t_res без головы точки

fig, ax = plt.subplots(figsize=(10.2, 7.9))
fig.patch.set_facecolor(SURFACE)
ax.set_facecolor(SURFACE)
ax.grid(color=GRID, lw=0.8)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color(AXIS)
ax.tick_params(colors=INK2, labelsize=11)
ax.set_xlabel("медиана промаха точки, м", color=INK2, fontsize=13)
ax.set_ylabel("медиана угла, °", color=INK2, fontsize=13)
ax.set_title("Угол и промах: что дала каждая потеря точки и t_res",
             color=DEEP, fontsize=17, fontweight="bold", loc="left", pad=14)

# полосы-ориентиры сетей без головы точки
ax.axhspan(CTRL_LO, CTRL_HI, color=ICE, alpha=0.55, zorder=1)
ax.text(0.985, (CTRL_LO + CTRL_HI) / 2, "контроль без головы точки: 1.187–1.192",
        ha="right", va="center", fontsize=11.5, color=INK2, transform=ax.get_yaxis_transform())
ax.axhline(TRES, color=DEEP, lw=1.2, ls=(0, (6, 4)), alpha=0.65, zorder=1)
ax.text(0.985, TRES + 0.008, "t_res без точки: 1.137", ha="right", va="bottom",
        fontsize=11.5, color=DEEP, transform=ax.get_yaxis_transform())

# путь улучшений и точки
xs = [p[1] for p in PTS]; ys = [p[2] for p in PTS]
for (x1, y1), (x2, y2), what in [
    ((PTS[0][1], PTS[0][2]), (PTS[1][1], PTS[1][2]), "форма потери"),
    ((PTS[1][1], PTS[1][2]), (PTS[2][1], PTS[2][2]), "набор точек"),
    ((PTS[2][1], PTS[2][2]), (PTS[3][1], PTS[3][2]), "+ t_res"),
]:
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.4,
                                shrinkA=16, shrinkB=18, connectionstyle="arc3,rad=-0.12"),
                zorder=2)
    ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.032, what, ha="center", va="bottom",
            fontsize=11, color=MUTED, style="italic")

for name, x, y, c, m in PTS:
    ax.scatter([x], [y], s=420 if m == "*" else 260, marker=m, color=c,
               edgecolor=SURFACE, linewidth=1.6, zorder=4)

# подписи точек — вручную, чтобы не наезжали
labels = [("между\nпрямыми", 0.906, 1.482, "left", 12),
          ("поперечный\nпромах", 0.744, 1.258, "left", -26),
          ("три\nточки", 0.933, 1.067, "left", 8),
          ("три точки + t_res", 0.880, 1.003, "left", -30)]
for t, x, y, ha, dy in labels:
    ax.annotate(t, (x, y), xytext=(10, dy), textcoords="offset points",
                fontsize=12.5, color=INK, fontweight="bold", ha=ha, va="center")

# указатель «куда лучше»
ax.annotate("", xy=(0.715, 0.975), xytext=(0.765, 1.025),
            arrowprops=dict(arrowstyle="-|>", color=EMBER, lw=1.6), zorder=2)
ax.text(0.762, 0.968, "лучше", color=EMBER, fontsize=12, style="italic")

ax.set_xlim(0.700, 0.990)
ax.set_ylim(0.950, 1.560)

fig.tight_layout(pad=1.4)
fig.text(0.01, 0.005, "медианы val (4800 событий), лучшая эпоха каждого прогона · стрелки — порядок "
         "экспериментов · полосы — сети без головы точки (промаха у них нет)",
         color=MUTED, fontsize=10)
out = os.path.expanduser("~/baikal/figures/angle_vs_point_2026-11-21.png")
fig.savefig(out, dpi=200, facecolor=SURFACE)
print("готово:", out)
