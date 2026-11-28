import csv, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "/Users/levossadtchi/baikal/scripts")
import os
import baikal_style as bs
CUR = os.environ.get("CURVES", "/tmp/curves")

def load(p, lr=False):
    ep, v, t = [], [], []
    with open(p) as f:
        for row in csv.reader(f):
            if len(row) < 2: continue
            ep.append(int(row[0])); v.append(float(row[1]))
            if lr: t.append(float(row[2]))
    return np.array(ep), np.array(v), (np.array(t) if lr else None)

e_t, v_t, _    = load(f"{CUR}/trc.csv")
e_p, v_p, l_p  = load(f"{CUR}/ps.csv", lr=True)
e_a, v_a, l_a  = load(f"{CUR}/pa.csv", lr=True)

def smooth(x, k=25):
    # скользящая медиана тем же окном 25, каким считает сторож расписания — чтобы
    # кривая на картинке была той же величиной, по которой расписание принимает решения
    return np.array([np.median(x[max(0, i - k + 1):i + 1]) for i in range(len(x))])

fig, (ax, bx) = plt.subplots(2, 1, figsize=(10.5, 7.4), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1], "hspace": 0.12})
bs.setup(ax, fig); bs.setup(bx)

for e, v, c, lab, lw in [
        (e_t, v_t, bs.THIRD,  "косинус на 3272 эпохи (контроль) — итог 1.187°", 1.8),
        (e_p, v_p, bs.MAIN,   "плато, терпение 250/500 — сам встал на 5743, итог 1.230°", 1.8),
        (e_a, v_a, bs.ACCENT, "плато, терпение 150/400 — идёт сейчас", 1.8)]:
    ax.plot(e, v, color=c, lw=0.6, alpha=0.22)
    ax.plot(e, smooth(v), color=c, lw=lw, label=lab)

# отметки итогов
ax.scatter([2894], [1.187], color=bs.THIRD, s=34, zorder=5)
ax.scatter([4486], [v_p[4485]], color=bs.MAIN, s=34, zorder=5)
ax.annotate("лучшее 4486", (4486, v_p[4485]), textcoords="offset points",
            xytext=(6, 14), fontsize=9, color=bs.INK2)
ax.annotate("лучшее 2894", (2894, 1.187), textcoords="offset points",
            xytext=(-96, 10), fontsize=9, color=bs.INK2)
ax.axvline(e_a[-1], color=bs.MUTED, lw=0.9, ls=(0, (4, 3)))
ax.annotate(f"сейчас {e_a[-1]}", (e_a[-1], 3.2), textcoords="offset points",
            xytext=(6, 0), fontsize=9, color=bs.MUTED)

ax.set_ylim(1.1, 3.4)
ax.set_ylabel("медиана угловой ошибки на валидации, °")
ax.set_title("Затухание шага: косинус против самоостановки по плато\n"
             "жирное — скользящая медиана по 25 эпохам, та же величина, по которой расписание решает",
             fontsize=12, color=bs.INK, loc="left", pad=12)
leg = ax.legend(frameon=False, fontsize=10, loc="upper right")
for t in leg.get_texts(): t.set_color(bs.INK2)

# косинус в журнале темпа не печатает — считаю по его же формуле расписания
e_c = np.arange(1, 3273)
l_c = 1e-5 + (1e-3 - 1e-5) * (1 + np.cos(np.pi * (e_c - 1) / 3271)) / 2
bx.plot(e_c, l_c, color=bs.THIRD, lw=1.8)
bx.plot(e_p, l_p, color=bs.MAIN, lw=1.8)
bx.plot(e_a, l_a, color=bs.ACCENT, lw=1.8)
bx.annotate("косинус (по формуле расписания)", (700, 3.3e-5), fontsize=9, color=bs.THIRD)
bx.annotate("плато 250/500 — пять ступеней", (2870, 2.2e-4), fontsize=9, color=bs.MAIN)
bx.annotate("150/400 — ступеней пока нет", (120, 3.0e-4), fontsize=9, color=bs.ACCENT)
bx.set_yscale("log"); bx.set_ylabel("шаг обучения")
bx.set_xlabel("виртуальная эпоха (200 батчей по 48 событий; 101.4 эпохи = один проход по данным)")
bx.set_xlim(0, 5900)
bx.grid(axis="y", color=bs.GRID, lw=0.8)

fig.savefig("/Users/levossadtchi/baikal/figures/decay_plateau_vs_cosine.png", dpi=165,
            bbox_inches="tight", facecolor=bs.SURFACE)
print("готово; последние точки:", f"trc {v_t[-1]:.3f}", f"ps {v_p[-1]:.3f}", f"pa {v_a[-1]:.3f}")
print("ступени темпа ps:", sorted(set(f"{x:.0e}" for x in l_p)))
print("ступени темпа pa:", sorted(set(f"{x:.0e}" for x in l_a)))
