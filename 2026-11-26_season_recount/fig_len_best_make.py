"""fig_len_best: лучшая сеть (tptres), сезон 2019 — медиана + IQR-заливка.

v3 (Лев 28.11): подписи бинов не должны слипаться — ось X по границам бинов числами;
аннотация IQR убрана (есть в подписи рисунка).
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = os.path.expanduser("~/baikal/2026-11-26_season_recount")
INK = "#161C27"
GREY = "#52514e"
ACC = "#C97152"
BG = "#fcfcfb"

z = dict(np.load(os.path.join(D, "dump_tptres.npz")))
s2019 = z["season"] == 2019
ang, miss, lens = z["ang"], z["miss"], z["lens"]

EDGES = [50, 75, 100, 125, 150, 200, 250, 300, 10 ** 6]
centers = [(a + b) / 2 for a, b in zip(EDGES[:-1], EDGES[1:])]

fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.0))
fig.patch.set_facecolor(BG)

stats = {}
for key in ("ang", "miss"):
    mids, q25, q75, ns = [], [], [], []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        m = s2019 & (lens >= lo) & (lens < hi) & np.isfinite(lens) & np.isfinite(z[key])
        v = z[key][m]
        mids.append(np.median(v)); q25.append(np.percentile(v, 25)); q75.append(np.percentile(v, 75))
        ns.append(m.sum())
    stats[key] = (np.array(mids), np.array(q25), np.array(q75), ns)

for ax, key, ylab in ((axes[0], "ang", "median angular error, deg"),
                      (axes[1], "miss", "median point miss, m")):
    mids, q25, q75, ns = stats[key]
    ax.set_facecolor(BG)
    ax.grid(color="#e6e5e1", lw=0.7)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c3c2b7")
    ax.tick_params(colors=GREY, labelsize=11)
    ax.fill_between(centers, q25, q75, color=ACC, alpha=0.18, linewidth=0)
    ax.plot(centers, mids, "-o", color=ACC, lw=2.2, markersize=6.5)
    ax.set_xticks(EDGES[:-1] + [300])
    ax.set_xticklabels([str(e) for e in EDGES[:-1]] + [">300"], fontsize=10.5)
    ax.set_xlim(48, 460)
    ax.set_xlabel("projected track length, m", color=GREY, fontsize=12)
    ax.set_ylabel(ylab, color=GREY, fontsize=12)
    for x, v in zip(centers, mids):
        ax.annotate(f"{v:.2f}", (x, v), textcoords="offset points", xytext=(0, 9),
                    ha="center", fontsize=9, color=GREY)

fig.tight_layout(pad=1.1)
out = os.path.expanduser("~/baikal/proceedings_mifi_2026/tex/fig_len_best.pdf")
fig.savefig(out)
print("готово:", out)
for key in ("ang", "miss"):
    mids, q25, q75, ns = stats[key]
    print(key, "медианы:", [f"{v:.2f}" for v in mids], "| n:", ns)
