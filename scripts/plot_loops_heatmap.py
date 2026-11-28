# -*- coding: utf-8 -*-
"""Хитмэп сетки L×N: абсолютная метрика и прирост от зацикливания."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["font.family"] = "DejaVu Sans"

LS, NS = [2, 4, 6], [1, 3, 6]
PARAMS = {2: "1.86 млн", 4: "3.46 млн", 6: "5.05 млн"}
VAL = {(2, 1): 0.9176, (2, 3): 0.9463, (2, 6): 0.9494,
       (4, 1): 0.9367, (4, 3): 0.9521, (4, 6): 0.9536,
       (6, 1): 0.9441, (6, 3): 0.9480}          # (6,6) не считали

A = np.array([[VAL.get((L, N), np.nan) for N in NS] for L in LS])
G = A - A[:, [0]]                                # прирост относительно N=1 в той же строке

fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6))

for ax, M, title, cmap, fmt, cbar_label in [
        (axes[0], A, "P@R0.95 (лучшее до 1947-й эпохи)", "viridis", "{:.4f}", "P@R0.95"),
        (axes[1], G, "Прирост от зацикливания (к N=1 той же строки)", "Oranges", "{:+.4f}", "Δ P@R0.95")]:
    masked = np.ma.masked_invalid(M)
    im = ax.imshow(masked, cmap=cmap, aspect="auto")
    ax.set_xticks(range(len(NS)), [f"N={n}" for n in NS])
    ax.set_yticks(range(len(LS)), [f"L={l}\n{PARAMS[l]}" for l in LS])
    ax.set_title(title, fontsize=11)
    for i in range(len(LS)):
        for j in range(len(NS)):
            v = M[i, j]
            if np.isnan(v):
                ax.text(j, i, "не считали\n42 ч, 15.6 ГБ", ha="center", va="center",
                        fontsize=7.5, color="#555")
                continue
            rel = (v - np.nanmin(masked)) / (np.nanmax(masked) - np.nanmin(masked) + 1e-12)
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=12.5,
                    color="white" if rel > 0.55 else "black",
                    fontweight="bold" if M is A and v == np.nanmax(masked) else "normal")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=cbar_label)
    ax.set_xlabel("N — число проходов через ядро")
axes[0].set_ylabel("L — слоёв в ядре")

fig.suptitle("Baikal-GVD · петлевые архитектуры, сигнал/шум · 18.7 млн событий — один полный проход, k=4 · 28.09.2026",
             fontsize=9.5, y=1.01)
fig.tight_layout()
out = os.path.expanduser("~/experiments/plots/loops_heatmap_2026-09-28.png")
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, dpi=150, bbox_inches="tight")
print("сохранено:", out)
