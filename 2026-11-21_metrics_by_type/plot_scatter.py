# -*- coding: utf-8 -*-
# Показательная россыпь событий: каждое событие — точка (промах × угол), панели nue2 и nuatm.
# Сети без головы точки — горизонтальные пунктиры (у них промаха нет). Медианы — жирные крестики.
# Данные: поэвентные дампы dump_*.npz из eval_by_type.py (протокол val 4800 событий, лучшая эпоха).
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys_path = os.path.expanduser("~/baikal/scripts")
import sys
sys.path.insert(0, sys_path)
from baikal_style import PALETTE, INK, INK2, MUTED, GRID, AXIS, SURFACE

DEEP, LAKE, SHALLOW, EMBER, SAND, ICE = PALETTE
D = os.path.expanduser("/tmp")  # сюда легли дампы

# сеть: (npz, подпись, цвет)
NETS = [
    ("dump_pl.npz",     "между прямыми",     SHALLOW),
    ("dump_pt.npz",     "поперечный промах", LAKE),
    ("dump_tp3.npz",    "три точки",         DEEP),
    ("dump_tptres.npz", "три точки + t_res", EMBER),
]
CTRL = (1.170, 1.288)   # контроль без точки: угол nue2 / nuatm (лучшие эпохи, s0)
TRES = (1.107, 1.306)   # t_res без точки

fig, axes = plt.subplots(1, 2, figsize=(14.5, 7.4), sharey=True)
fig.patch.set_facecolor(SURFACE)

for ax, idx, name, cline in ((axes[0], 1, "nue2 — каскадные", CTRL[0]),
                             (axes[1], 0, "nuatm — атмосферные", CTRL[1])):
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    ax.grid(color=GRID, lw=0.7, which="major")
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=11)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(0.04, 60); ax.set_ylim(0.15, 60)
    ax.set_title(name, color=DEEP, fontsize=15, fontweight="bold", pad=10)

    for f, label, c in NETS:
        z = np.load(os.path.join(D, f))
        ang, m, typ = z["ang"], z["miss"], z["typ"]
        sel = typ == idx
        x, y = m[sel], ang[sel]
        ok = (x > 0.02) & (y > 0.02)
        x, y = x[ok], y[ok]
        sub = np.arange(len(x))
        if len(x) > 100:  # Лев 20.11: достаточно 100 точек на сеть
            sub = np.random.default_rng(0).choice(len(x), 100, replace=False)
        ax.scatter(x[sub], y[sub], s=10, color=c, alpha=0.6, linewidths=0, zorder=2)
        med = (np.median(x), np.median(y))
        ax.scatter(med[0], med[1], marker="X", s=260, color=c,
                   edgecolor=SURFACE, linewidth=1.4, zorder=5)
        ax.annotate(f"{label}: {med[1]:.2f}° / {med[0]:.2f} м", med,
                    xytext=(9, -4), textcoords="offset points",
                    fontsize=11, color=c if c != SHALLOW else "#3f7fa0",
                    fontweight="bold", va="center", zorder=6)

    # ориентиры сетей без головы точки
    ax.axhline(cline, color=INK2, lw=1.1, ls=(0, (5, 4)), alpha=0.7, zorder=3)
    ax.axhline(TRES[idx], color=EMBER, lw=1.1, ls=(0, (5, 4)), alpha=0.8, zorder=3)
    ax.text(0.05, cline * 1.04, "контроль без головы точки", fontsize=10, color=INK2, va="bottom")
    ax.text(0.05, TRES[idx] * 0.96, "t_res без точки", fontsize=10, color=EMBER, va="top")

axes[0].set_ylabel("медиана угла события, ° — по оси Y каждое событие", color=INK2, fontsize=12)
axes[0].set_xlabel("промах события, м", color=INK2, fontsize=12)
axes[1].set_xlabel("промах события, м", color=INK2, fontsize=12)

fig.suptitle("Россыпь событий: угол × промах — каждая точка одно событие",
             color=DEEP, fontsize=17, fontweight="bold", x=0.015, ha="left", y=0.985)
fig.text(0.015, 0.932, "4 точечные сети, 4800 событий каждая (лучшая эпоха); жирные крестики — "
         "медианы; пунктиры — сети без головы точки", color=INK2, fontsize=11)
fig.tight_layout(rect=(0.01, 0.01, 0.99, 0.915), pad=1.2)
out = os.path.expanduser("~/baikal/figures/scatter_events_2026-11-21.png")
fig.savefig(out, dpi=170, facecolor=SURFACE)
print("готово:", out)
