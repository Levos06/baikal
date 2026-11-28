"""Рисунок архитектуры для статьи ICPPA: петлевой MPNN с per-hit головами (v2).

Палитра и стиль — как у остальных рисунков статьи (fig_len/fig_pareto):
чернила #161616, синие #4A74A4/#69ACC6/#334565, акцент #C97152.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon

INK = "#161616"
BLUE = "#4A74A4"
BLUE2 = "#69ACC6"
DARK = "#334565"
ACC = "#C97152"
GREY = "#8A9BA0"

fig, ax = plt.subplots(figsize=(12.6, 6.0))
fig.patch.set_facecolor("white")
ax.set_facecolor("white")
ax.set_xlim(0, 126)
ax.set_ylim(0, 60)
ax.axis("off")


def box(x, y, w, h, fc, ec=INK, lw=1.5, rounding=1.6, zorder=2):
    b = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={rounding}",
                       fc=fc, ec=ec, lw=lw, zorder=zorder)
    ax.add_patch(b)
    return b


def arrow(x1, y1, x2, y2, color=INK, lw=1.7, style="-|>", zorder=3, ls="-", **kw):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=14,
                        color=color, lw=lw, zorder=zorder, linestyle=ls,
                        shrinkA=3, shrinkB=3, **kw)
    ax.add_patch(a)


# ---------- A. граф: хиты + мастер-вершина ----------
ax.text(16, 49.0, "hit graph", ha="center", color=INK, fontsize=13.5)
ax.text(16, 46.4, "one vertex per hit;\nmaster vertex per event", ha="center",
        color=GREY, fontsize=10.5, va="top")
hit_xy = [(4, 27), (8, 34), (14, 37), (21, 34), (26, 27), (8, 20), (15, 18), (22, 21)]
edges = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 4), (1, 5),
         (3, 7)]
for a, b in edges:
    (x1, y1), (x2, y2) = hit_xy[a], hit_xy[b]
    ax.plot([x1, x2], [y1, y2], color=BLUE2, lw=1.0, zorder=2)
for i, (hx, hy) in enumerate(hit_xy):
    ax.add_patch(Circle((hx, hy), 1.05, fc="#dfe8f2", ec=BLUE, lw=1.3, zorder=4))
mx, my = 15, 39.6
for i in (1, 2, 3):
    hx, hy = hit_xy[i]
    ax.plot([hx, mx], [hy, my], color=DARK, lw=1.1, ls=(0, (2, 2)), zorder=2)
ax.add_patch(Polygon([(mx, my + 2.0), (mx + 2.0, my), (mx, my - 2.0), (mx - 2.0, my)],
                     closed=True, fc=DARK, ec=INK, lw=1.3, zorder=5))

# ---------- A -> B ----------
arrow(29, 27, 40.5, 27, lw=2.0)

# ---------- B. общий оператор с петлёй ----------
bx, by, bw, bh = 41, 19, 26, 16
box(bx, by, bw, bh, "#f2f6fa", ec=BLUE, lw=1.8)
ax.text(bx + bw / 2, by + bh - 4.6, "shared message-passing", ha="center", color=INK,
        fontsize=13)
ax.text(bx + bw / 2, by + bh - 8.6, "operator ($L = 2$ layers)", ha="center", color=INK,
        fontsize=13)
ax.text(bx + bw / 2, by + 3.6, "states of hit vertices are updated", ha="center",
        color=GREY, fontsize=10.5)
# петля: дуга над боксом, крупно
arrow(bx + bw - 4, by + bh + 0.3, bx + 4, by + bh + 0.3, color=ACC, lw=2.4,
      connectionstyle="arc3,rad=-0.35")
ax.text(bx + bw / 2, by + bh + 8.2, "$N = 3$ passes of the same operator",
        ha="center", color=ACC, fontsize=13)

# ---------- B -> головы ----------
arrow(bx + bw, by + bh - 3, 77, 42.5, lw=2.0)
arrow(bx + bw, by + 4, 77, 16, lw=2.0)

# ---------- C. головы события ----------
box(77.5, 36.5, 46.5, 12.5, "#fdf3ee", ec=ACC, lw=1.6)
ax.text(100.7, 45.6, "direction head: $\\mathbf{n}$", ha="center", color=INK,
        fontsize=12.5)
ax.text(100.7, 41.6, "point head: $\\mathbf{p} = \\mathbf{p}_{\\mathrm{anchor}}"
        " + 30~\\mathrm{m}\\cdot\\delta$", ha="center", color=INK, fontsize=12.5)
ax.text(100.7, 38.2, "losses: angle at every pass (averaged), point miss",
        ha="center", color=GREY, fontsize=10)

# ---------- D. per-hit головы ----------
box(77.5, 10, 46.5, 12, "#eef4f8", ec=BLUE, lw=1.5)
ax.text(100.7, 18.6, "per-hit heads: signal/noise, $t_{\\mathrm{res}}$",
        ha="center", color=INK, fontsize=12.5)
ax.text(100.7, 14.8, "auxiliary losses", ha="center", color=GREY,
        fontsize=10)

# ---------- примечания ----------
ax.text(54, 9.2, "after every pass the master vertex yields\nthe current direction and point "
        "prediction", ha="center", color=DARK, fontsize=10.5,
        va="top")
box(2, 2, 30, 5.6, "white", ec=GREY, lw=1.1, rounding=1.2)
ax.text(17, 4.8, "weights initialized from the trained\nsignal/noise network of the "
        "first stage", ha="center", va="center", color=INK, fontsize=10)

fig.tight_layout(pad=0.4)
out = "/Users/levossadtchi/baikal/proceedings_mifi_2026/tex/fig_arch.pdf"
fig.savefig(out)
print("готово:", out)
