"""Медианный угол по проходам (1..3): контроль vs три точки + t_res.

Числа — лучшие эпохи журналов: lad_trc_s0 (эпоха 2894) и tptres_s1 (эпоха 3002), 62.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK = "#161616"
GREY = "#52514e"
ACC = "#C97152"
BG = "#fcfcfb"

passes = [1, 2, 3]
control = [2.203, 1.321, 1.130]
best = [2.367, 1.281, 0.963]

fig, ax = plt.subplots(figsize=(7.2, 4.9))
fig.patch.set_facecolor(BG)
ax.set_facecolor(BG)
ax.grid(color="#e6e5e1", lw=0.7)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color("#c3c2b7")
ax.tick_params(colors=GREY, labelsize=11)
ax.set_xlabel("refinement pass", color=GREY, fontsize=12.5)
ax.set_ylabel("median angular error, deg", color=GREY, fontsize=12.5)
ax.set_xticks(passes)
ax.set_xlim(0.85, 3.15)
ax.set_ylim(0.85, 2.65)

ax.plot(passes, control, "--o", color="#6b6a64", lw=2.0, markersize=8,
        label="control (no point head)")
ax.plot(passes, best, "-*", color=ACC, lw=2.2, markersize=14,
        label="three points + $t_{\\mathrm{res}}$")
for x, y in zip(passes, control):
    ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=(0, 9),
                ha="center", fontsize=10, color="#6b6a64")
for x, y in zip(passes, best):
    ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=(0, -16),
                ha="center", fontsize=10, color=ACC)
ax.legend(loc="upper right", fontsize=11, frameon=False)
fig.tight_layout(pad=1.2)
out = "/Users/levossadtchi/baikal/proceedings_mifi_2026/tex/fig_passes.pdf"
fig.savefig(out)
print("готово:", out)
