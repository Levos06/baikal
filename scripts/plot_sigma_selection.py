"""Медиана угловой ошибки в зависимости от доли самых уверенных событий (по σ) — dir_best_v1.

Палитра проекта «Сумерки над водой» из baikal_style.py: все типы — главный сумеречный синий,
атмосферные — терракота, астрофизические — светлая вода. Линии подписаны прямо на графике."""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from baikal_style import MAIN, SECOND, THIRD, INK, INK2, SURFACE, setup  # noqa: E402

d = np.load(sys.argv[1])
out = sys.argv[2]
err, sigma, ty, nstr, nsig = d["err"], d["sigma"], d["ty"], d["nstr"], d["nsig"]
n = len(err)
F = np.arange(1, 101)


def curve(e, order):
    m = len(e)
    return np.array([np.median(e[order[:max(1, int(np.ceil(f / 100 * m)))]]) for f in F])


c_all = curve(err, np.argsort(sigma, kind="stable"))
rich = nstr * 1000 + nsig
c_rich = curve(err, np.argsort(-rich, kind="stable"))
c_type = {}
for k in (0, 1):
    mk = ty == k
    c_type[k] = curve(err[mk], np.argsort(sigma[mk], kind="stable"))

rng = np.random.default_rng(0)
boot = []
for _ in range(200):
    i = rng.integers(0, n, n)
    boot.append(curve(err[i], np.argsort(sigma[i], kind="stable")))
lo, hi = np.percentile(boot, [16, 84], axis=0)

SURF = SURFACE
BLUE, ORANGE, AQUA = MAIN, SECOND, THIRD
fig, ax = plt.subplots(figsize=(10, 6.2), dpi=150)
setup(ax, fig)

ax.fill_between(F, lo, hi, color=BLUE, alpha=0.15, linewidth=0)
ax.plot(F, c_type[0], color=ORANGE, lw=2, label="атмосферные (nuatm), отбор по σ")
ax.plot(F, c_type[1], color=AQUA, lw=2, label="астрофизические (nue2), отбор по σ")
ax.plot(F, c_all, color=BLUE, lw=2.4, label="все типы, отбор по σ")
# пунктир — поверх тёмной линии: справа они сходятся и совпадают, иначе пунктир под ней пропадает
ax.plot(F, c_rich, color=INK2, lw=1.5, ls=(0, (4, 3)), zorder=4, label="все типы, отбор по числу гирлянд и хитов")

for f in (10, 50, 100):
    y = c_all[f - 1]
    ax.plot([f], [y], "o", ms=8, color=BLUE, mec=SURF, mew=2, zorder=5)
    ax.annotate(f"{y:.1f}°", (f, y), xytext=(0, 11), textcoords="offset points",
                ha="center", color=INK, fontsize=11, fontweight="bold")

ends = [(c_type[0][-1], "атм. нейтрино", ORANGE), (c_all[-1], "все", BLUE),
        (c_type[1][-1], "астроф. нейтрино", AQUA)]
for y, txt, col in ends:
    ax.plot([101.2, 103], [y, y], color=col, lw=3, solid_capstyle="butt", clip_on=False)
    ax.text(103.8, y, txt, va="center", color=INK, fontsize=10.5, clip_on=False)

ax.set_xlim(0, 100)
ax.set_ylim(0, max(c_type[0].max(), c_all.max()) * 1.08)
ax.set_xlabel("оставлено самых уверенных событий, % (по возрастанию σ)", color=INK2)
ax.set_ylabel("медиана угловой ошибки, градусы", color=INK2)
ax.legend(loc="upper left", frameon=False, fontsize=10, labelcolor=INK)
fig.suptitle("Точность направления в зависимости от доли самых уверенных событий",
             x=0.06, ha="left", fontsize=14, fontweight="bold", color=INK)
ax.set_title(f"Сеть dir_best_v1 (двухступенчатая + физический конус + σ). Val: {n} событий, прошедших фильтр "
             f"сигнал/шум (~95 %).\nЗаливка — 68 % бутстрепа по событиям для синей линии.",
             loc="left", fontsize=9.5, color=INK2)
fig.subplots_adjust(left=0.07, right=0.80, top=0.84, bottom=0.1)
fig.savefig(out, facecolor=SURF)
print("сохранено", out)
for f in (5, 10, 20, 30, 50, 70, 100):
    print(f"  {f:3d} %: все {c_all[f-1]:5.1f}°  [{lo[f-1]:.1f}–{hi[f-1]:.1f}]  nuatm {c_type[0][f-1]:5.1f}°  "
          f"nue2 {c_type[1][f-1]:5.1f}°  по богатству {c_rich[f-1]:5.1f}°")
