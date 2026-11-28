"""График к вторнику 27.10: угловая ошибка от длины трека, в виде для презентации.

Поручение Ивана Вячеславовича (встреча 23.10): «зависимость ошибки от длины трека — максимального
расстояния между сигнальными ОМ», отдельно по типам, к вторнику, в презентационном виде.

Что изменено против первой версии (`plots.py`, график 2) и почему:
- две панели вместо четырёх кривых в одной: nuatm и nue2 на общей шкале, каждый со своим катом;
- у каждой точки — доверительный интервал медианы (бутстреп, 68 %). Без него кривая nuatm в кате
  выглядела изломанной на 180 м, хотя в этой корзине всего 63 события: излом укладывается в шум;
- корзины меньше 20 событий не рисуются вовсе, а число событий в каждой подписано строкой наверху
  панели: под точками подписи налезали на кривую и уходили за ось;
- шрифты и линии крупнее — под проектор.

Данные: data/metrics.npz (16 000 событий val, сеть мягкого фильтра; dump_metrics.py).
Запуск: ~/.venvs/pg/bin/python plot_track_length.py
"""
import sys

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, "/Users/levossadtchi/baikal/scripts")
from baikal_style import PALETTE, INK, INK2, MUTED, GRID, AXIS, SURFACE  # noqa: E402

D = "/Users/levossadtchi/baikal/2026-10-23_metrics_for_ivan/data"
OUT = "/Users/levossadtchi/baikal/2026-10-23_metrics_for_ivan"
DEEP, LAKE, SHALLOW, TERRA, SAND, ICE = PALETTE
EDGES = np.array([0, 70, 100, 130, 160, 200, 250, 300, 400, 600])
MIN_N = 20
RNG = np.random.default_rng(0)

mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "figure.dpi": 170,
                     "savefig.dpi": 170, "savefig.facecolor": SURFACE})


def binned(x, e, mask, edges=EDGES, boots=2000):
    """Медиана ошибки по корзинам длины и 68-процентный интервал медианы (бутстреп)."""
    xs, med, lo, hi, cnt = [], [], [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = mask & (x >= a) & (x < b)
        n = int(m.sum())
        if n < MIN_N:
            continue
        v = e[m]
        bs = np.median(RNG.choice(v, size=(boots, n), replace=True), axis=1)
        xs.append(float(np.median(x[m])))
        med.append(float(np.median(v)))
        lo.append(float(np.percentile(bs, 16)))
        hi.append(float(np.percentile(bs, 84)))
        cnt.append(n)
    return map(np.array, (xs, med, lo, hi, cnt))


def panel(ax, err, ln, mask_type, cut, title):
    for in_cut, col, lab in ((False, SHALLOW, "все события"), (True, DEEP, "в кате 8:2")):
        x, med, lo, hi, n = binned(ln, err, mask_type & (cut == in_cut))
        if not len(x):
            continue
        ax.fill_between(x, lo, hi, color=col, alpha=0.18, lw=0)
        ax.plot(x, med, "-" if in_cut else "--", color=col, lw=3.0 if in_cut else 1.8,
                marker="o" if in_cut else None, ms=7, label=lab, zorder=3)
        if in_cut:   # число событий — ровной строкой наверху, чтобы не спорить с кривой
            for xi, ni in zip(x, n):
                ax.annotate(f"{ni}", (xi, 0.97), xycoords=("data", "axes fraction"),
                            ha="center", va="top", fontsize=9.5, color=MUTED)
    ax.set_title(title, color=INK, fontsize=15, pad=8, loc="left")
    ax.set_xlabel("длина трека, м", color=INK2)
    ax.set_yscale("log")
    ax.set_yticks([1, 2, 5, 10, 20, 50])
    ax.set_yticklabels(["1", "2", "5", "10", "20", "50"])
    ax.set_ylim(0.62, 110)
    ax.set_xlim(60, 540)
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, lw=0.9)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2)


def main():
    d = np.load(f"{D}/metrics.npz")
    err, typ, cut, ln = d["err"], d["typ"], d["cut"].astype(bool), d["len_true"]
    ok = np.isfinite(err)

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.3), sharey=True, facecolor=SURFACE)
    panel(axes[0], err, ln, ok & (typ == 0), cut, "nuatm — атмосферные мюонные нейтрино")
    panel(axes[1], err, ln, ok & (typ == 1), cut, "nue2 — электронные нейтрино")
    axes[0].set_ylabel("медиана угловой ошибки, градусы", color=INK2)

    # одна подпись серий на обе панели, строкой под заголовком: в самих панелях она ложилась на кривые
    fig.legend(handles=[Line2D([], [], color=SHALLOW, ls="--", lw=1.8, label="все события"),
                        Line2D([], [], color=DEEP, lw=3.0, marker="o", ms=7, label="в кате 8:2")],
               loc="upper left", bbox_to_anchor=(0.012, 0.875), ncol=2, frameon=False,
               fontsize=12.5, handlelength=2.6, columnspacing=2.4, labelcolor=INK2)
    fig.suptitle("Точность направления определяется длиной трека", fontsize=18, color=INK,
                 x=0.012, ha="left", y=0.995)
    fig.text(0.012, 0.915, "длина трека = максимальное расстояние между сигнальными ОМ события",
             fontsize=13, color=MUTED, ha="left")
    fig.text(0.012, 0.012,
             "Полоса — 68-процентный доверительный интервал медианы (бутстреп); серым наверху — число "
             "событий в корзине; корзины меньше 20 событий не показаны.\n"
             "16 000 событий val, сеть: петля L2×N3, мягкий фильтр хитов (порог 0.01). "
             "Кат 8:2 — больше 8 сигнальных хитов не меньше чем на 2 гирляндах.",
             ha="left", color=MUTED, fontsize=10.5)
    fig.tight_layout(rect=(0, 0.075, 1, 0.815))
    fig.savefig(f"{OUT}/2_error_vs_track_length_презентация.png", bbox_inches="tight")
    print("сохранено:", f"{OUT}/2_error_vs_track_length_презентация.png")

    for k, nm in ((0, "nuatm"), (1, "nue2")):
        x, med, lo, hi, n = binned(ln, err, ok & (typ == k) & cut)
        print(f"{nm} в кате:", ", ".join(f"{xi:.0f} м: {mi:.2f}° [{l:.2f}; {h:.2f}] n={ni}"
                                         for xi, mi, l, h, ni in zip(x, med, lo, hi, n)))


if __name__ == "__main__":
    main()
