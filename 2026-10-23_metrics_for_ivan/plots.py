"""Четыре графика, которые попросил Иван Вячеславович 23.10 (два из них — со сроком).

1. precision–recall по трём типам событий для лучшей сети сигнал/шум (база L2×N3 + полносвязный,
   признаки v2.3, стратифицированный test) — для его доклада.
2. Ошибка направления от длины трека (максимальное расстояние между сигнальными ОМ) — К ВТОРНИКУ.
3. Ошибка направления от энергии нейтрино, отдельно nuatm и nue2.
4. Отбор по σ в его форме: порог σ от ∞ к 0 → доля оставленных событий против медианной и
   максимальной ошибки (его слова: «параметр кривой — как раз сигма»).

Данные: data/metrics.npz (dump_metrics.py, 16 000 событий val, сеть мягкого фильтра),
data/fclast_L2_N3_v23_s0.npz + data/_meta.npz (предсказания сигнал/шум на test).
Запуск: ~/.venvs/pg/bin/python plots.py
"""
import sys

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

sys.path.insert(0, "/Users/levossadtchi/baikal/scripts")
from baikal_style import PALETTE, INK, INK2, MUTED, GRID, AXIS, SURFACE  # noqa: E402

D = "/Users/levossadtchi/baikal/2026-10-23_metrics_for_ivan/data"
OUT = "/Users/levossadtchi/baikal/2026-10-23_metrics_for_ivan"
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
        ax.set_title(title, color=INK, fontsize=12.5, fontweight="bold", loc="left", pad=10)


def pr_curve(score, y):
    o = np.argsort(-score)
    t = np.cumsum(y[o])
    rec = t / y.sum()
    prec = t / np.arange(1, len(o) + 1)
    return rec, np.maximum.accumulate(prec[::-1])[::-1]     # огибающая: precision при recall ≥ x


# ───────────────── 1. precision–recall, сигнал/шум ─────────────────
meta = np.load(f"{D}/_meta.npz")
p = np.load(f"{D}/fclast_L2_N3_v23_s0.npz")["p"]
y, typ = meta["y"].astype(int), meta["typ"].astype(int)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), facecolor=SURFACE)
names = {0: ("ШАЛ (muatm)", DEEP), 1: ("атмосферные ν (nuatm)", LAKE), 2: ("астрофизические ν (nue2)", TERRA)}
for k, (nm, col) in names.items():
    m = typ == k
    rec, prec = pr_curve(p[m], y[m])
    for ax in axes:
        ax.plot(rec, prec, color=col, lw=2.2, label=nm)
    i = np.searchsorted(rec, 0.95)
    axes[1].plot(0.95, prec[i], "o", color=col, ms=7, mec=SURFACE, mew=1.5)
    dy = {0: -17, 1: 11, 2: -17}[k]        # подписи разведены, иначе nuatm и nue2 налезают друг на друга
    axes[1].annotate(f"{prec[i]:.4f}", (0.95, prec[i]), textcoords="offset points",
                     xytext=(-9, dy), color=col, fontsize=10.5, fontweight="bold", ha="right")
frame(axes[0], "полнота (recall)", "чистота (precision)", "Сигнал/шум: чистота против полноты")
axes[0].set_xlim(0, 1); axes[0].set_ylim(0, 1.02); axes[0].legend(frameon=False, loc="lower left", fontsize=10)
frame(axes[1], "полнота (recall)", "", "Увеличено: область большой полноты")
axes[1].set_xlim(0.85, 1.001); axes[1].set_ylim(0.9, 1.002)
axes[1].axvline(0.95, color=AXIS, ls=":", lw=1.2)
fig.text(0.5, 0.005, "Лучшая сеть: петля L2×N3 с полносвязным слоем, признаки v2.3; стратифицированный test, "
                     "по 40 000 событий каждого типа, чекпоинт эпохи 1800.",
         ha="center", color=MUTED, fontsize=9.5)
fig.tight_layout(rect=(0, 0.035, 1, 1))
fig.savefig(f"{OUT}/1_precision_recall.png", bbox_inches="tight")
plt.close(fig)

# ───────────────── метрики направления ─────────────────
M = np.load(f"{D}/metrics.npz")
err, typ_d, en, cut = M["err"], M["typ"], M["energy"], M["cut"].astype(bool)
ln, sg = M["len_true"], M["sigma"]
ok = ~np.isnan(err)


def binned(x, mask, edges):
    """медиана ошибки и 68-й процентиль по корзинам x"""
    mid, med, q68, n = [], [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = mask & (x >= a) & (x < b)
        if m.sum() < 25:
            continue
        mid.append(np.sqrt(a * b) if a > 0 and edges[0] > 0 else (a + b) / 2)
        med.append(np.median(err[m])); q68.append(np.quantile(err[m], 0.68)); n.append(int(m.sum()))
    return np.array(mid), np.array(med), np.array(q68), np.array(n)


# ───────────────── 2. ошибка от длины трека (к вторнику) ─────────────────
fig, ax = plt.subplots(figsize=(7.4, 4.6), facecolor=SURFACE)
edges = np.array([0, 40, 70, 100, 130, 160, 200, 250, 300, 400, 600])
for k, (nm, col) in TYPES.items():
    for in_cut, ls, lab in ((True, "-", "в кате 8:2"), (False, ":", "вне ката")):
        m = ok & (typ_d == k) & (cut == in_cut)
        x, med, q68, n = binned(ln, m, edges)
        if len(x) < 2:
            continue
        ax.plot(x, med, ls, color=col, lw=2.4 if in_cut else 1.4, marker="o" if in_cut else None,
                ms=5, label=f"{nm}, {lab}")
        if in_cut:
            ax.fill_between(x, med, q68, color=col, alpha=0.12, lw=0)
frame(ax, "длина трека: максимальное расстояние между сигнальными ОМ, м", "медиана угловой ошибки, градусы",
      "Точность направления растёт с длиной трека")
ax.set_yscale("log"); ax.set_yticks([1, 2, 5, 10, 20, 50]); ax.set_yticklabels(["1", "2", "5", "10", "20", "50"])
ax.legend(frameon=False, fontsize=10)
fig.text(0.5, 0.005, "Заливка — от медианы до 68-го процентиля. 16 000 событий val; сеть: петля L2×N3, "
                     "мягкий фильтр (порог 0.01), признаки v1.", ha="center", color=MUTED, fontsize=9)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(f"{OUT}/2_error_vs_track_length.png", bbox_inches="tight")
plt.close(fig)

# ───────────────── 3. ошибка от энергии ─────────────────
fig, ax = plt.subplots(figsize=(7.4, 4.6), facecolor=SURFACE)
eedges = np.logspace(np.log10(20), np.log10(2e5), 11)
for k, (nm, col) in TYPES.items():
    for in_cut, ls, lab in ((True, "-", "в кате 8:2"), (False, ":", "вне ката")):
        m = ok & (typ_d == k) & (cut == in_cut)
        x, med, q68, n = binned(en, m, eedges)
        if len(x) < 2:
            continue
        ax.plot(x, med, ls, color=col, lw=2.4 if in_cut else 1.4, marker="o" if in_cut else None,
                ms=5, label=f"{nm}, {lab}")
frame(ax, "энергия нейтрино, ГэВ", "медиана угловой ошибки, градусы", "Точность направления и энергия")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_yticks([1, 2, 5, 10, 20, 50]); ax.set_yticklabels(["1", "2", "5", "10", "20", "50"])
ax.legend(frameon=False, fontsize=10)
fig.tight_layout()
fig.savefig(f"{OUT}/3_error_vs_energy.png", bbox_inches="tight")
plt.close(fig)

# ───────────────── 4. отбор по σ в форме Ивана Вячеславовича ─────────────────
fig, ax = plt.subplots(figsize=(7.4, 4.6), facecolor=SURFACE)
for k, (nm, col) in TYPES.items():
    m = ok & (typ_d == k) & cut
    s, e = sg[m], err[m]
    o = np.argsort(s)
    e = e[o]
    frac = np.arange(1, len(e) + 1) / len(e)
    med = np.array([np.median(e[:i]) for i in range(1, len(e) + 1)])
    mx = np.maximum.accumulate(e)
    ax.plot(frac, med, "-", color=col, lw=2.4, label=f"{nm}: медиана")
    ax.plot(frac, mx, ":", color=col, lw=1.6, label=f"{nm}: максимум")
frame(ax, "доля оставленных событий (порог σ двигается от 0 к ∞)", "угловая ошибка, градусы",
      "Отбор по предсказанной σ: события в кате")
ax.set_yscale("log"); ax.set_yticks([0.5, 1, 2, 5, 10, 20, 50])
ax.set_yticklabels(["0.5", "1", "2", "5", "10", "20", "50"])
ax.set_xlim(0, 1); ax.legend(frameon=False, fontsize=9.5, ncol=2)
fig.text(0.5, 0.005, "События отсортированы по предсказанной сетью σ; для каждой доли показаны медианная и "
                     "максимальная ошибка среди оставленных.", ha="center", color=MUTED, fontsize=9)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(f"{OUT}/4_sigma_selection.png", bbox_inches="tight")
plt.close(fig)

print("готово: 1_precision_recall.png, 2_error_vs_track_length.png, 3_error_vs_energy.png, 4_sigma_selection.png")
for k, (nm, _) in TYPES.items():
    m = ok & (typ_d == k) & cut
    print(f"  {nm} в кате: {m.sum()} событий, медиана {np.median(err[m]):.2f}°, "
          f"длина трека медиана {np.median(ln[m]):.0f} м, 10 % по σ: "
          f"{np.median(np.sort(err[m][np.argsort(sg[m])][:max(1, m.sum() // 10)])):.2f}°")
