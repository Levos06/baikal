# -*- coding: utf-8 -*-
"""График сетки L×N. Числа читаются из логов, окна сравнения одинаковые для всех прогонов.

Запускается на сервере: python3 ~/experiments/scripts_plot_loops_grid.py
"""
import os, glob, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["font.family"] = "DejaVu Sans"

DIR = os.path.expanduser("~/experiments/2026-09-22_mpnn_loop_k4")
CUTOFF = 1947          # один полный проход по данным
WINDOW = 100           # окно усреднения профиля, ОДНО И ТО ЖЕ для всех прогонов
RUNS = {"L2×N1": "train_ctrlA_L2_N1.log", "L2×N3": "train_loop_L2_N3.log", "L2×N6": "train_L2_N6.log",
        "L4×N1": "train_L4_N1.log", "L4×N3": "train_L4_N3.log", "L4×N6": "train_L4_N6.log",
        "L6×N1": "train_ctrlB_L6_N1.log", "L6×N3": "train_L6_N3.log"}
PARAMS = {2: "1.86 млн", 4: "3.46 млн", 6: "5.05 млн"}


def read(path):
    """Возвращает (лучшее до CUTOFF, профиль по проходам в окне [CUTOFF-WINDOW, CUTOFF])."""
    best, prof, cnt = 0.0, [], 0
    for line in open(path, encoding="utf-8"):
        if not re.match(r"^\d+ \|", line):
            continue
        f = line.split("|")
        ep = int(f[0]); v = float(f[10])
        if ep <= CUTOFF:
            best = max(best, v)
        if CUTOFF - WINDOW < ep <= CUTOFF:
            vals = [float(x) for x in f[11].split()]
            if not prof:
                prof = [0.0] * len(vals)
            prof = [a + b for a, b in zip(prof, vals)]
            cnt += 1
    return best, [p / cnt for p in prof] if cnt else []


data = {}
for name, fn in RUNS.items():
    p = os.path.join(DIR, fn)
    if os.path.exists(p):
        data[name] = read(p)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
COLS = {2: "#1f77b4", 4: "#d62728", 6: "#2ca02c"}
for L in (2, 4, 6):
    pts = [(N, data[f"L{L}×N{N}"][0]) for N in (1, 3, 6) if f"L{L}×N{N}" in data]
    ax1.plot([p[0] for p in pts], [p[1] for p in pts], "o-", color=COLS[L], lw=2,
             label=f"{L} слоя в ядре · {PARAMS[L]} параметров")
    for n, v in pts:
        dy = -15 if (L == 2 and n == 3) else 9
        ax1.annotate(f"{v:.4f}", (n, v), textcoords="offset points", xytext=(0, dy),
                     ha="center", fontsize=8.5, color=COLS[L])
ax1.axhline(0.9558, ls="--", c="gray", lw=1)
ax1.text(1.05, 0.9563, "master_edge12 = 0.9558 — лидер прежней серии,\nу него есть полносвязный слой",
         fontsize=7, color="gray", va="bottom")
ax1.set_xlabel("N — число проходов через ядро")
ax1.set_ylabel(f"P@R0.95 на валидации (лучшее до {CUTOFF}-й эпохи)")
ax1.set_title("Петли и глубина взаимозаменяемы", fontsize=11)
ax1.set_xticks([1, 3, 6]); ax1.set_ylim(0.915, 0.9605)
ax1.legend(fontsize=8.5, loc="lower right"); ax1.grid(alpha=.3)

for name, (_, prof) in sorted(data.items()):
    if len(prof) < 2:
        continue
    ax2.plot(range(1, len(prof) + 1), prof, "o-" if "N6" in name else "o--", lw=1.8, label=name)
ax2.set_xlabel("номер прохода")
ax2.set_ylabel("P@R0.95, снятая после этого прохода")
ax2.set_title(f"Профиль по проходам, окно эпох {CUTOFF-WINDOW+1}–{CUTOFF} у всех", fontsize=11)
ax2.legend(fontsize=8.5, loc="lower right"); ax2.grid(alpha=.3)

fig.suptitle("Baikal-GVD · петлевые архитектуры, сигнал/шум · 18.7 млн событий — один полный проход, k=4 · 28.09.2026",
             fontsize=9.5, y=1.0)
fig.tight_layout()
out = os.path.expanduser("~/experiments/plots/loops_grid_2026-09-28.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=150, bbox_inches="tight")
print("сохранено:", out)
