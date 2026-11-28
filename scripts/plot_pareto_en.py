# -*- coding: utf-8 -*-
"""Фронт Парето главы петель — английская версия для конференции (просьба Ивана Вячеславовича 28.10).

Русская версия (scripts/plot_pareto.py) не трогается, она ещё нужна.

Отличия:
  - все подписи по-английски;
  - пунктир подписан «best loop-free network» (формулировка Льва 28.10) и вынесен в легенду,
    чтобы не лежать текстом поверх поля;
  - звёздочка одна — L2×N3 (решение Льва 28.10);
  - подписи точек расставляются автоматически: для каждой перебираются места вокруг точки и берётся
    первое, где рамка текста не задевает НИ другую подпись, НИ маркеры, НИ линию фронта, НИ пунктир,
    НИ легенду, НИ край поля. В конце то же самое проверяется заново и ПЕЧАТАЕТСЯ.

Запуск на кластере, где лежат логи: python3 plot_pareto_en.py
"""
import os
import re
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.transforms import Bbox

matplotlib.rcParams["font.family"] = "DejaVu Sans"
DIR = os.path.expanduser("~/experiments/2026-09-22_mpnn_loop_k4")
CUTOFF = 1947
BASELINE = 0.9558          # master_edge12 — лучшая сеть прежней серии, без циклов
STAR_KEEP = (2, 3)         # какую полносвязную точку показываем
# Контроль главы: шесть слоёв ПОДРЯД (без цикла), полносвязный через слой (fc_period=2).
# Показывается по ключу --with-control; без ключа картинка прежняя.
WITH_CTRL = "--with-control" in sys.argv
CTRL_COL = "#ff7f0e"

RUNS = {  # тег -> (L, N, полносвязный)
    "ctrlA_L2_N1": (2, 1, "none"), "loop_L2_N3": (2, 3, "none"),
    "loop_L2_N3_seed1": (2, 3, "none"), "loop_L2_N3_seed2": (2, 3, "none"),
    "L2_N6": (2, 6, "none"),
    "L3_N1": (3, 1, "none"), "L3_N2": (3, 2, "none"), "L3_N3": (3, 3, "none"),
    "L3_N6": (3, 6, "none"),
    "L4_N1": (4, 1, "none"), "L4_N3": (4, 3, "none"), "L4_N6": (4, 6, "none"),
    "ctrlB_L6_N1": (6, 1, "none"), "ctrlB_L6_N1_seed1": (6, 1, "none"),
    "ctrlB_L6_N1_seed2": (6, 1, "none"), "L6_N3": (6, 3, "none"),
    "fclast_L3_N2": (3, 2, "last"), "fclast_L2_N3": (2, 3, "last"),
    "fclast_L3_N3": (3, 3, "last"), "fctail_L3_N3": (3, 3, "tail"),
    "seq_L6_fc2": (6, 1, "seq_fc2"), "seq_L6_fc2_seed1": (6, 1, "seq_fc2"),
    "seq_L6_fc2_seed2": (6, 1, "seq_fc2"),
}
COLS = {2: "#1f77b4", 3: "#9467bd", 4: "#d62728", 6: "#2ca02c"}   # цвета прежней картинки сохранены
STAR_COL = "#c0392b"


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

pts = [{"L": L, "N": N, "fc": fc, "cost": L * N, "mean": sum(v) / len(v),
        "lo": min(v), "hi": max(v), "n": len(v)} for (L, N, fc), v in sorted(vals.items())]
base = [p for p in pts if p["fc"] == "none"]
star = [p for p in pts if p["fc"] == "last" and (p["L"], p["N"]) == STAR_KEEP]
ctrl = [p for p in pts if p["fc"] == "seq_fc2"] if WITH_CTRL else []
front = sorted([p for p in base
                if not any(q["cost"] <= p["cost"] and q["mean"] > p["mean"] for q in base)],
               key=lambda p: p["cost"])

# ---------------------------------------------------------------- рисование
fig, ax = plt.subplots(figsize=(11.0, 6.4))
for p in base:
    ax.errorbar(p["cost"], p["mean"],
                yerr=[[p["mean"] - p["lo"]], [p["hi"] - p["mean"]]] if p["n"] > 1 else None,
                fmt="o", ms=9, color=COLS[p["L"]], capsize=4, zorder=3)
ax.plot([p["cost"] for p in front], [p["mean"] for p in front], "-", c="black", lw=1.4,
        alpha=.55, zorder=2, label="Pareto front")
for p in star:
    ax.plot(p["cost"], p["mean"], "*", ms=24, color=STAR_COL, zorder=4,
            label="fully-connected layer inside the loop")
for i, p in enumerate(ctrl):
    ax.errorbar(p["cost"], p["mean"],
                yerr=[[p["mean"] - p["lo"]], [p["hi"] - p["mean"]]] if p["n"] > 1 else None,
                fmt="D", ms=10, color=CTRL_COL, capsize=4, zorder=4,
                label="6 layers in sequence, fully-connected every 2nd (control)" if i == 0 else None)
ax.axhline(BASELINE, ls="--", c="gray", lw=1, label=f"best loop-free network = {BASELINE:.4f}")
for L in sorted(COLS):
    if any(p["L"] == L for p in base):
        ax.plot([], [], "o", color=COLS[L], label=f"{L} layers in the core")

ax.set_xlabel("cost: L × N — layer applications per forward pass")
ax.set_ylabel(f"P@R0.95 (best up to epoch {CUTOFF}; whiskers — spread over seeds)")
ax.set_title("What the cost of a forward pass buys", fontsize=13)
ax.grid(alpha=.3)
ax.legend(fontsize=9, loc="lower right", framealpha=.95)
xs = [p["cost"] for p in base + star + ctrl]
ys = [p["mean"] for p in base + star + ctrl]
ax.set_xlim(min(xs) - 1.5, max(xs) + 4.5)
ax.set_ylim(min(ys) - 0.0025, max(ys) + 0.0030)
fig.tight_layout()

# ---------------------------------------------------------------- подписи без наложений
fig.canvas.draw()
rend = fig.canvas.get_renderer()


def seg_hits_box(p0, p1, bb, pad=2.0):
    """Пересекает ли отрезок прямоугольник (алгоритм Лианга–Барски)."""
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


MR = 9 / 2 * fig.dpi / 72 + 4                      # радиус маркера в пикселях плюс зазор
obst_boxes, obst_segs = [], []
for p in base + star + ctrl:
    x, y = ax.transData.transform((p["cost"], p["mean"]))
    r = MR * (2.6 if p in star else 1.15 if p in ctrl else 1.0)
    obst_boxes.append(Bbox.from_extents(x - r, y - r, x + r, y + r))
fr = [ax.transData.transform((p["cost"], p["mean"])) for p in front]
obst_segs += [(fr[i], fr[i + 1]) for i in range(len(fr) - 1)]
xl0, xl1 = ax.get_xlim()
obst_segs.append((ax.transData.transform((xl0, BASELINE)), ax.transData.transform((xl1, BASELINE))))
legend_box = ax.get_legend().get_window_extent(rend)
obst_boxes.append(legend_box)
frame = ax.get_window_extent(rend)

def candidates(min_dx):
    """Места вокруг точки: сначала ближние и ровные по высоте, потом дальше и выше/ниже.
    Горизонтальный отступ начинается от радиуса маркера — иначе подпись ляжет на сам маркер."""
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
for p in star:
    texts.append(place(f"L{p['L']}×N{p['N']} + fully-connected", (p["cost"], p["mean"]), STAR_COL, 10,
                       min_dx=int(MR * 2.6) + 6))          # звезда крупная, подписи нужен отступ побольше
for p in ctrl:
    texts.append(place("L6 sequential, FC every 2nd", (p["cost"], p["mean"]), CTRL_COL, 9,
                       min_dx=int(MR * 1.15) + 6))
for p in sorted(base, key=lambda q: -q["mean"]):
    texts.append(place(f"L{p['L']}×N{p['N']}", (p["cost"], p["mean"]), COLS[p["L"]], 9))

# ---------------------------------------------------------------- проверка и сохранение
fig.canvas.draw()
rend = fig.canvas.get_renderer()
final = [(t.get_text(), t.get_window_extent(rend)) for t in texts]
bad = [f"{a} / {b}" for i, (a, ba) in enumerate(final) for (b, bb) in final[i + 1:] if ba.overlaps(bb)]
bad += [f"{a} / маркер" for a, ba in final if any(ba.overlaps(o) for o in obst_boxes[:-1])]
bad += [f"{a} / легенда" for a, ba in final if ba.overlaps(legend_box)]
bad += [f"{a} / линия" for a, ba in final if any(seg_hits_box(u, v, ba) for u, v in obst_segs)]
print("наложений всего:", len(bad), *bad, sep="\n  " if bad else " ")

out = os.path.expanduser("~/experiments/plots/pareto_en_ctrl.png" if WITH_CTRL
                         else "~/experiments/plots/pareto_en.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=200, bbox_inches="tight")
print("фронт:", "  ".join(f"L{p['L']}×N{p['N']}:{p['mean']:.4f}" for p in front))
print("звёздочка:", "  ".join(f"L{p['L']}×N{p['N']}:{p['mean']:.4f}" for p in star))
if ctrl:
    print("контроль seq_L6_fc2:", "  ".join(f"{p['mean']:.4f} (зёрен {p['n']}, "
                                            f"{p['lo']:.4f}–{p['hi']:.4f})" for p in ctrl))
print("сохранено:", out)
