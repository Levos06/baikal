import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = "/tmp"
BINS = [(0, 100), (100, 150), (150, 200), (200, 300), (300, 10 ** 6)]
CENTERS = [50, 125, 175, 250, 400]
BNAMES = ["<100", "100–150", "150–200", "200–300", ">300"]

RUNS = [
    ("v2_lad0.npz", "control (s0)", "#161616", "s"),
    ("v2_pl.npz", "skew-lines distance", "#69ACC6", "o"),
    ("v2_pt.npz", "transverse miss", "#4A74A4", "o"),
    ("v2_tp3.npz", "three points (K=3)", "#334565", "o"),
    ("v2_tptres.npz", "three points + $t_{res}$", "#C97152", "*"),
]

fig, ax = plt.subplots(figsize=(8.6, 5.6))
fig.patch.set_facecolor("#fcfcfb")
ax.set_facecolor("#fcfcfb")
ax.grid(color="#e6e5e1", lw=0.7)
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color("#c3c2b7")
ax.tick_params(colors="#52514e", labelsize=11)
ax.set_xlabel("projected track length covered by hits, m", color="#52514e", fontsize=12.5)
ax.set_ylabel("median angular error, deg", color="#52514e", fontsize=12.5)
ax.set_xticks(CENTERS)
ax.set_xticklabels(BNAMES)
ax.set_xlim(20, 460)

for f, name, color, marker in RUNS:
    z = np.load(os.path.join(D, f))
    ang, lens = z["ang"], z["lens"]
    vals = []
    for lo, hi in BINS:
        m = (lens >= lo) & (lens < hi) & np.isfinite(ang)
        vals.append(np.median(ang[m]) if m.sum() > 20 else np.nan)
    ls = "-" if marker == "*" else "--"
    ax.plot(CENTERS, vals, ls, marker=marker, markersize=12 if marker == "*" else 8,
            color=color, linewidth=2.2, label=name, zorder=3)

leg = ax.legend(loc="upper right", fontsize=11, frameon=False)
fig.tight_layout(pad=1.2)
out = os.path.expanduser("~/baikal/proceedings_mifi_2026/tex/fig_len.pdf")
fig.savefig(out)
print("готово:", out)
