# -*- coding: utf-8 -*-
"""Фронт Парето по семейству без полносвязного слоя + точка с полносвязным (звёздочка)."""
import os, re
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["font.family"] = "DejaVu Sans"
DIR = os.path.expanduser("~/experiments/2026-09-22_mpnn_loop_k4")
CUTOFF = 1947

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
}


def read(path):
    best, last = 0.0, 0
    for line in open(path, encoding="utf-8"):
        if not re.match(r"^\d+ \|", line):
            continue
        f = line.split("|"); ep = int(f[0]); last = ep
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
star = [p for p in pts if p["fc"] == "last"]
front = sorted([p for p in base
                if not any(q["cost"] <= p["cost"] and q["mean"] > p["mean"] for q in base)],
               key=lambda p: p["cost"])

fig, ax = plt.subplots(figsize=(9.5, 5.8))
COLS = {2: "#1f77b4", 3: "#9467bd", 4: "#d62728", 6: "#2ca02c"}
for p in base:
    ax.errorbar(p["cost"], p["mean"],
                yerr=[[p["mean"] - p["lo"]], [p["hi"] - p["mean"]]] if p["n"] > 1 else None,
                fmt="o", ms=9, color=COLS[p["L"]], capsize=4, zorder=3)
    near = [q for q in base if q["cost"] == p["cost"] and abs(q["mean"] - p["mean"]) < 0.004]
    k = sorted(near, key=lambda q: -q["mean"]).index(p)
    ax.annotate(f"L{p['L']}×N{p['N']}", (p["cost"], p["mean"]), textcoords="offset points",
                xytext=(9, 3 - 11 * k), fontsize=8.5, color=COLS[p["L"]])
ax.plot([p["cost"] for p in front], [p["mean"] for p in front], "-", c="black", lw=1.4,
        alpha=.55, zorder=2, label="фронт Парето")

for i, p in enumerate(sorted(star, key=lambda q: -q["mean"])):
    ax.plot(p["cost"], p["mean"], "*", ms=22, color="#c0392b", zorder=4,
            label="полносвязный слой в цикле" if i == 0 else None)
    ax.annotate(f"L{p['L']}×N{p['N']} + полносвязный", (p["cost"], p["mean"]),
                textcoords="offset points", xytext=(13, -3), fontsize=9, color="#c0392b")

ax.axhline(0.9558, ls="--", c="gray", lw=1)
ax.text(12, 0.9552, "master_edge12 = 0.9558 — лидер прежней серии",
        fontsize=7.5, color="gray", va="top")
for L in sorted(COLS):
    if any(p["L"] == L for p in base):
        ax.plot([], [], "o", color=COLS[L], label=f"{L} слоя в ядре")
ax.set_xlabel("цена: L × N — применений слоя за прямой проход")
ax.set_ylabel(f"P@R0.95 (лучшее до {CUTOFF}-й эпохи; усы — размах по зёрнам)")
ax.set_title("Что покупается ценой прохода", fontsize=12)
ax.grid(alpha=.3); ax.legend(fontsize=8.5, loc="lower right")
fig.tight_layout()
out = os.path.expanduser("~/experiments/plots/pareto_2026-10-01.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=150, bbox_inches="tight")
print("фронт (без полносвязного):", "  ".join(f"L{p['L']}×N{p['N']}:{p['mean']:.4f}" for p in front))
print("звёздочка:", "  ".join(f"L{p['L']}×N{p['N']}:{p['mean']:.4f}" for p in star))
print("сохранено:", out)
