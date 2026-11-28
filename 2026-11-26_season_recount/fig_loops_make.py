"""fig_loops: выбор L и N — P@R0.95 против суммарной сложности L*N (сигнал/шум)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK = "#161616"
GREY = "#52514e"
ACC = "#C97152"
BG = "#fcfcfb"

# (L, N, P@R0.95)
pts = [(2, 1, 0.9176), (4, 1, 0.9367), (6, 1, 0.9441), (2, 3, 0.9463),
       (2, 6, 0.9494), (4, 3, 0.9521), (6, 3, 0.9480), (4, 6, 0.9536)]
x = [L * N for L, N, _ in pts]
y = [p for _, _, p in pts]

fig, ax = plt.subplots(figsize=(8.2, 4.6))
fig.patch.set_facecolor(BG)
ax.set_facecolor(BG)
ax.grid(color="#e6e5e1", lw=0.7)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color("#c3c2b7")
ax.tick_params(colors=GREY, labelsize=11)
ax.set_xlabel("total complexity, layers × passes ($L \\times N$)", color=GREY, fontsize=12.5)
ax.set_ylabel("best P@R0.95, signal/noise task", color=GREY, fontsize=12.5)
ax.set_xlim(0, 27)
ax.set_ylim(0.912, 0.960)

# линия по минимальной сложности каждой группы
ax.plot([2, 6, 12, 24], [0.9176, 0.9463, 0.9494, 0.9536], "--", color="#b9b8ae",
        lw=1.2, zorder=1)

for (L, N, p) in pts:
    chosen = (L, N) == (2, 3)
    ax.plot([L * N], [p], marker="*" if chosen else "o",
            markersize=16 if chosen else 8,
            color=ACC if chosen else (GREY if N == 1 else "#4A74A4"),
            zorder=4)
    dy = -0.0016 if (L, N) in ((4, 6), (6, 3)) else 0.0012
    ax.annotate(f"$L={L},N={N}$", (L * N, p + dy), ha="center",
                va="bottom" if dy > 0 else "top", fontsize=10, color=INK)

ax.annotate("same complexity:\nmore passes beat more layers", (6, 0.9305),
            ha="left", fontsize=10, color=GREY)
ax.annotate("chosen", (6, 0.9505), ha="center", fontsize=10.5, color=ACC)

fig.tight_layout(pad=1.2)
out = "/Users/levossadtchi/baikal/proceedings_mifi_2026/tex/fig_loops.pdf"
fig.savefig(out)
print("готово:", out)
