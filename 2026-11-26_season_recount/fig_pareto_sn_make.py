#!/usr/bin/env python3
"""fig_pareto_sn: фронт Парето выбора L и N на сигнал/шуме — версия для статьи.

По scripts/plot_pareto_en.py (англ. версия, Иван 28.10), правки Льва 27.11:
убрать звезду (полносвязный вариант) и пунктир (лидер прежней серии), оси по-английски,
стиль статьи. Запуск на 62, где лежат логи: python3 fig_pareto_sn_make.py
"""
import os
import re
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.transforms import Bbox

matplotlib.rcParams["font.family"] = "DejaVu Sans"
DIR = os.path.expanduser("~/experiments/2026-09-22_mpnn_loop_k4")
CUTOFF = 1947
INK = "#161C27"
GREY = "#52514e"
GRID = "#e8e6e0"
BG = "#fcfcfb"
ACC = "#C97152"

RUNS = {
    "ctrlA_L2_N1": (2, 1), "loop_L2_N3": (2, 3), "loop_L2_N3_seed1": (2, 3),
    "loop_L2_N3_seed2": (2, 3), "L2_N6": (2, 6),
    "L3_N1": (3, 1), "L3_N2": (3, 2), "L3_N3": (3, 3), "L3_N6": (3, 6),
    "L4_N1": (4, 1), "L4_N3": (4, 3), "L4_N6": (4, 6),
    "ctrlB_L6_N1": (6, 1), "ctrlB_L6_N1_seed1": (6, 1), "ctrlB_L6_N1_seed2": (6, 1),
    "L6_N3": (6, 3),
}
COLS = {2: "#1f77b4", 3: "#9467bd", 4: "#d62728", 6: "#2ca02c"}


def read(path):
    best, last = 0.0, 0
    for line in open(path, encoding="utf-8"):
        if not re.match(r"^\d+ \|", line):
            continue
        f = line.split("|")
        ep = int(f[0])
        last = ep
        if ep <= CUTOFF:
            best = max(best, float(f[10]))
    return best, last


vals = defaultdict(list)
for tag, key in RUNS.items():
    p = os.path.join(DIR, f"train_{tag}.log")
    if not os.path.exists(p):
        continue
    b, last = read(p)
    if last >= CUTOFF:
        vals[key].append(b)

pts = [{"L": L, "N": N, "cost": L * N, "mean": sum(v) / len(v),
        "lo": min(v), "hi": max(v), "n": len(v)} for (L, N), v in sorted(vals.items())]
front = sorted([p for p in pts
                if not any(q["cost"] <= p["cost"] and q["mean"] > p["mean"] for q in pts)],
               key=lambda p: p["cost"])

# ---------------------------------------------------------------- рисование
fig, ax = plt.subplots(figsize=(8.2, 4.8))
fig.patch.set_facecolor(BG)
ax.set_facecolor(BG)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color("#c3c2b7")
ax.grid(color=GRID, lw=0.7)
ax.set_axisbelow(True)
ax.tick_params(colors=GREY, labelsize=11)

for p in pts:
    ax.errorbar(p["cost"], p["mean"],
                yerr=[[p["mean"] - p["lo"]], [p["hi"] - p["mean"]]] if p["n"] > 1 else None,
                fmt="o", ms=7, color=COLS[p["L"]], capsize=3, zorder=3)
ax.plot([p["cost"] for p in front], [p["mean"] for p in front], "-", c=INK, lw=1.6,
        alpha=0.75, zorder=2, label="Pareto front")
for L in sorted(COLS):
    if any(p["L"] == L for p in pts):
        ax.plot([], [], "o", color=COLS[L], label=f"{L} layers in the core")

ax.set_xlabel("total complexity: layers × passes ($L \\times N$)", fontsize=12, color=GREY)
ax.set_ylabel("best P@R0.95, signal/noise task\n(whiskers — spread over seeds)",
              fontsize=12, color=GREY)
ax.legend(fontsize=10, loc="lower right", framealpha=0.95)
xs = [p["cost"] for p in pts]
ys = [p["mean"] for p in pts]
ax.set_xlim(min(xs) - 1.5, max(xs) + 4.5)
ax.set_ylim(min(ys) - 0.0025, max(ys) + 0.0030)
fig.tight_layout()

# ---------------------------------------------------------------- подписи без наложений
fig.canvas.draw()
rend = fig.canvas.get_renderer()


def seg_hits_box(p0, p1, bb, pad=2.0):
    (x0, y0), (x1, y1) = p0, p1
    xmin, xmax, ymin, ymax = bb.x0 - pad, bb.x1 + pad, bb.y0 - pad, bb.y1 + pad
    dx, dy = x1 - x0, y1 - y0
    t0, t1 = 0.0, 1.0
    for pp, qq in ((-dx, x0 - xmin), (dx, xmax - x0), (-dy, y0 - ymin), (dy, ymax - y0)):
        if pp == 0:
            if qq < 0:
                return False
        else:
            r = qq / pp
            if pp < 0:
                if r > t1:
                    return False
                t0 = max(t0, r)
            else:
                if r < t0:
                    return False
                t1 = min(t1, r)
    return True


MR = 7 / 2 * fig.dpi / 72 + 4
obst_boxes, obst_segs = [], []
for p in pts:
    x, y = ax.transData.transform((p["cost"], p["mean"]))
    r = MR * 1.15
    obst_boxes.append(Bbox.from_extents(x - r, y - r, x + r, y + r))
fr = [ax.transData.transform((p["cost"], p["mean"])) for p in front]
obst_segs += [(fr[i], fr[i + 1]) for i in range(len(fr) - 1)]
legend_box = ax.get_legend().get_window_extent(rend)
obst_boxes.append(legend_box)
frame = ax.get_window_extent(rend)


def candidates(min_dx):
    out = []
    for dy in (0, -17, 17, -34, 34, -51, 51):
        for dx in (min_dx, -min_dx, min_dx + 16, -(min_dx + 16)):
            out.append((dx, dy))
    out += [(0, 26), (0, -28)]
    return out


def place(label, xy, color, size, min_dx=14):
    fp = FontProperties(family="DejaVu Sans", size=size)
    w, h, _ = rend.get_text_width_height_descent(label, fp, False)
    ax_px, ay_px = ax.transData.transform(xy)
    best, best_bad = None, 10 ** 9
    for dx, dy in candidates(min_dx):
        x0 = ax_px + dx if dx >= 0 else ax_px + dx - w
        y0 = ay_px + dy - h / 2
        bb = Bbox.from_extents(x0, y0, x0 + w, y0 + h)
        bad = sum(bb.overlaps(o) for o in placed)
        bad += sum(bb.overlaps(o) for o in obst_boxes)
        bad += sum(seg_hits_box(u, v, bb) for u, v in obst_segs)
        bad += 0 if (frame.x0 <= bb.x0 and bb.x1 <= frame.x1
                     and frame.y0 <= bb.y0 and bb.y1 <= frame.y1) else 1
        if bad == 0:
            best = (dx, dy, bb)
            break
        if bad < best_bad:
            best, best_bad = (dx, dy, bb), bad
    dx, dy, bb = best
    placed.append(bb)
    return ax.annotate(label, xy, textcoords="offset points", xytext=(dx, dy),
                       ha="left" if dx >= 0 else "right", va="center",
                       fontsize=size, color=color, zorder=6)


placed, texts = [], []
for p in sorted(pts, key=lambda q: -q["mean"]):
    texts.append(place(f"$L={p['L']},N={p['N']}$", (p["cost"], p["mean"]),
                       COLS[p["L"]], 9))

# ---------------------------------------------------------------- проверка и сохранение
fig.canvas.draw()
rend = fig.canvas.get_renderer()
final = [(t.get_text(), t.get_window_extent(rend)) for t in texts]
bad = [f"{a} / {b}" for i, (a, ba) in enumerate(final) for (b, bb) in final[i + 1:] if ba.overlaps(bb)]
bad += [f"{a} / маркер" for a, ba in final if any(ba.overlaps(o) for o in obst_boxes[:-1])]
bad += [f"{a} / легенда" for a, ba in final if ba.overlaps(legend_box)]
bad += [f"{a} / линия" for a, ba in final if any(seg_hits_box(u, v, ba) for u, v in obst_segs)]
print("наложений всего:", len(bad), *bad, sep="\n  " if bad else " ")

out = os.path.expanduser("~/experiments/2026-11-26_season_recount/fig_pareto_sn.pdf")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=200, bbox_inches="tight")
print("фронт:", "  ".join(f"L{p['L']}xN{p['N']}:{p['mean']:.4f}" for p in front))
print("сохранено:", out)
