"""Парето-фронт линий реконструкции: (медианный угол) x (медианный промах).

Числа — из таблицы tab:main (дампы eval_by_type, протокол val 4800).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK = "#161616"
BLUE = "#4A74A4"
BLUE2 = "#69ACC6"
DARK = "#334565"
ACC = "#C97152"
GREY = "#8A9BA0"
BG = "#fcfcfb"

# (медианный угол, медианный промах, подпись, цвет, маркер) — сезон 2019
NETS = [
    (1.430, 0.881, "skew-lines distance", BLUE2, "o"),
    (1.213, 0.712, "transverse miss", BLUE, "o"),
    (1.023, 0.888, "three points ($K=3$)", DARK, "o"),
    (0.963, 0.849, "three points + $t_{\\mathrm{res}}$", ACC, "*"),
]

fig, ax = plt.subplots(figsize=(8.4, 5.8))
fig.patch.set_facecolor(BG)
ax.set_facecolor(BG)
ax.grid(color="#e6e5e1", lw=0.7)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color("#c3c2b7")
ax.tick_params(colors="#52514e", labelsize=11)
ax.set_xlabel("median angular error, deg", color="#52514e", fontsize=12.5)
ax.set_ylabel("median point miss, m", color="#52514e", fontsize=12.5)
ax.set_xlim(0.92, 1.50)
ax.set_ylim(0.68, 0.95)

# парето-фронт: transverse miss (0.712) <-> three points + t_res (0.963)
front_x = [1.213, 0.963]
front_y = [0.712, 0.849]
ax.plot(front_x, front_y, ls="--", color=ACC, lw=1.8, zorder=2)
ax.text(1.088, 0.778, "Pareto front", color=ACC, fontsize=11.5, rotation=27,
        ha="center", va="center")

for x, y, name, c, m in NETS:
    ax.plot([x], [y], marker=m, markersize=15 if m == "*" else 9, color=c, zorder=4)
lab_off = {
    "skew-lines distance": (0.008, 0.006, "left"),
    "transverse miss": (0.010, -0.011, "left"),
    "three points ($K=3$)": (0.010, 0.005, "left"),
    "three points + $t_{\\mathrm{res}}$": (0.012, 0.007, "left"),
}
for x, y, name, c, m in NETS:
    dx, dy, ha = lab_off[name]
    ax.text(x + dx, y + dy, name, color=c, fontsize=11.5, ha=ha,
            va="bottom" if dy > 0 else "top")

fig.tight_layout(pad=1.2)
out = "/Users/levossadtchi/baikal/proceedings_mifi_2026/tex/fig_pareto.pdf"
fig.savefig(out)
print("готово:", out)
