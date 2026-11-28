"""Кривая отбора по σ (пункт 8 Ивана Вячеславовича) и её калибровка — для сети 1.7° в кате.

Два графика:
1. Отбор по σ в его форме: порог σ движется от 0 к ∞, по осям доля оставленных событий и
   медианная/максимальная ошибка среди оставленных. Серым пунктиром — та же кривая у сети 2.5°,
   по которой пункт считался 23.10, чтобы видно было, что изменилось.
2. Калибровка: эмпирическая доля событий с θ < k·σ против двух эталонов — полунормального
   (θ как отсчёт нормальной величины, как в потере θ²·exp(−s) + s) и Рэлея (двумерный угол).
   Критерий назван в NOTES.md до прогона: σ калиброванна, если кривая легла на один из эталонов.

Данные: data/metrics_add_sigma_s0.npz (dump_sigma.py на 64), data/metrics_2026-10-23.npz (сеть 2.5°).
Запуск: ~/.venvs/pg/bin/python plot_sigma.py
"""
import math
import sys

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

sys.path.insert(0, "/Users/levossadtchi/baikal/scripts")
from baikal_style import PALETTE, INK, INK2, MUTED, GRID, AXIS, SURFACE  # noqa: E402

HERE = "/Users/levossadtchi/baikal/2026-10-27_sigma_curve"
DEEP, LAKE, SHALLOW, TERRA, SAND, ICE = PALETTE
TYPES = {0: ("nuatm", LAKE), 1: ("nue2", TERRA)}
mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "figure.dpi": 160,
                     "savefig.dpi": 160, "savefig.facecolor": SURFACE})


def frame(ax, xlab, ylab, title=None):
    ax.set_facecolor(SURFACE)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=10)
    ax.set_xlabel(xlab, color=INK2)
    ax.set_ylabel(ylab, color=INK2)
    if title:
        ax.set_title(title, color=INK, fontsize=12.5, pad=10)


def load(path):
    d = np.load(path)
    ok = ~np.isnan(d["err"])
    return d, ok


new, ok_n = load(f"{HERE}/data/metrics_add_sigma_s0.npz")
try:
    old, ok_o = load(f"{HERE}/data/metrics_2026-10-23.npz")
except FileNotFoundError:
    old, ok_o = None, None


def curve(err, sig):
    """Ошибка среди оставленных при движении порога σ от 0 к ∞."""
    o = np.argsort(sig)
    e = err[o]
    frac = np.arange(1, len(e) + 1) / len(e)
    med = np.array([np.median(e[:i]) for i in range(1, len(e) + 1)])
    return frac, med, np.maximum.accumulate(e)


# ───────────────── 1. отбор по σ ─────────────────
fig, ax = plt.subplots(figsize=(7.4, 4.6), facecolor=SURFACE)
for k, (nm, col) in TYPES.items():
    m = ok_n & (new["typ"] == k) & (new["cut"] == 1)
    f, med, mx = curve(new["err"][m], new["sigma"][m])
    ax.plot(f, med, "-", color=col, lw=2.4, label=f"{nm}: медиана")
    ax.plot(f, mx, ":", color=col, lw=1.6, label=f"{nm}: максимум")
if old is not None:
    m = ok_o & (old["cut"] == 1)
    f, med, _ = curve(old["err"][m], old["sigma"][m])
    ax.plot(f, med, "--", color=MUTED, lw=1.6, label="сеть 2.5° (23.10): медиана, оба типа")
frame(ax, "доля оставленных событий (порог σ двигается от 0 к ∞)", "угловая ошибка, градусы",
      "Отбор по предсказанной σ: события в кате, сеть 1.7°")
ax.set_yscale("log"); ax.set_yticks([0.2, 0.5, 1, 2, 5, 10, 20, 50])
ax.set_yticklabels(["0.2", "0.5", "1", "2", "5", "10", "20", "50"])
ax.set_xlim(0, 1); ax.legend(frameon=False, fontsize=9.5, ncol=2)
fig.text(0.5, 0.005, "События отсортированы по предсказанной сетью σ; для каждой доли показаны медианная и "
                     "максимальная ошибка среди оставленных.", ha="center", color=MUTED, fontsize=9)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(f"{HERE}/1_sigma_selection.png", bbox_inches="tight")
plt.close(fig)

# ───────────────── 2. калибровка σ ─────────────────
m = ok_n & (new["cut"] == 1)
# σ сеть предсказывает в радианах (потеря считает θ через angle_rad), ошибка в дампе — в градусах.
r = new["err"][m] / np.rad2deg(new["sigma"][m])
ks = np.linspace(0.05, 3.0, 120)
emp = np.array([(r < k).mean() for k in ks])
halfnorm = np.array([math.erf(k / np.sqrt(2)) for k in ks])   # θ ~ |N(0,σ)|
rayleigh = 1 - np.exp(-ks ** 2 / 2)

fig, ax = plt.subplots(figsize=(7.0, 4.6), facecolor=SURFACE)
ax.plot(ks, emp, "-", color=DEEP, lw=2.6, label="измерено: доля событий с θ < k·σ")
ax.plot(ks, halfnorm, "--", color=LAKE, lw=1.8, label="эталон: полунормальный (0.683 при k=1)")
ax.plot(ks, rayleigh, "--", color=TERRA, lw=1.8, label="эталон: Рэлей, двумерный угол (0.393)")
for k in (1, 2):
    ax.axvline(k, color=GRID, lw=0.8)
frame(ax, "порог k (в единицах предсказанной σ)", "доля событий с θ < k·σ",
      "Калибровка σ: события в кате, сеть 1.7°")
ax.set_xlim(0, 3); ax.set_ylim(0, 1); ax.legend(frameon=False, fontsize=9.5, loc="lower right")
fig.tight_layout()
fig.savefig(f"{HERE}/2_sigma_calibration.png", bbox_inches="tight")
plt.close(fig)

# ───────────────── числа ─────────────────
print(f"событий в кате с предсказанием: {m.sum()}")
print(f"медиана в кате: {np.median(new['err'][m]):.2f}°")
for k in (1, 2):
    print(f"  P(θ < {k}σ) = {(r < k).mean():.3f}   эталоны: полунормальный "
          f"{[0.683, 0.954][k - 1]}, Рэлей {[0.393, 0.865][k - 1]}")
for frac in (1.0, 0.5, 0.1):
    o = np.argsort(new["sigma"][m]); e = new["err"][m][o]
    i = max(1, int(round(frac * len(e))))
    print(f"  оставлено {frac:.0%}: медиана {np.median(e[:i]):.2f}°, максимум {e[:i].max():.1f}°")
for k, (nm, _) in TYPES.items():
    mm = ok_n & (new["typ"] == k) & (new["cut"] == 1)
    print(f"  {nm} в кате: {mm.sum()} событий, медиана {np.median(new['err'][mm]):.2f}°")
