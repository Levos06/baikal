"""Угловая ошибка от длины трека у двух сетей: «только фильтр» и «фильтр + кат при обучении».

Просьба Ивана Вячеславовича 25.10: «можешь потом для этих двух сетей построить угловую ошибку в зависимости
от длины трека, как на графиках выше?» Вопрос, который он проверяет: почему обучение на событиях ката даёт
метрики хуже, и не в том ли дело, что данных ката мало.

Оценка у обеих сетей одна и та же: 16 000 событий val, кат по истинной разметке, событие в событие
(индексы сверены). Длина трека — максимальное расстояние между ОМ с истинными сигнальными хитами.
Запуск: ~/.venvs/pg/bin/python plot_cut_vs_length.py
"""
import sys

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, "/Users/levossadtchi/baikal/scripts")
from baikal_style import PALETTE, INK, INK2, MUTED, GRID, AXIS, SURFACE  # noqa: E402

D = "/Users/levossadtchi/baikal/2026-10-25_cut_vs_length/data"
OUT = "/Users/levossadtchi/baikal/2026-10-25_cut_vs_length"
DEEP, LAKE, SHALLOW, TERRA, SAND, ICE = PALETTE
EDGES = np.array([0, 100, 130, 160, 200, 250, 300, 400, 600])
MIN_N = 20
RNG = np.random.default_rng(0)
mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "figure.dpi": 170,
                     "savefig.dpi": 170, "savefig.facecolor": SURFACE})


def binned(x, e, mask, boots=2000):
    xs, med, lo, hi, cnt = [], [], [], [], []
    for a, b in zip(EDGES[:-1], EDGES[1:]):
        m = mask & (x >= a) & (x < b)
        n = int(m.sum())
        if n < MIN_N:
            continue
        v = e[m]
        bs = np.median(RNG.choice(v, size=(boots, n), replace=True), axis=1)
        xs.append(float(np.median(x[m]))); med.append(float(np.median(v)))
        lo.append(float(np.percentile(bs, 16))); hi.append(float(np.percentile(bs, 84)))
        cnt.append(n)
    return map(np.array, (xs, med, lo, hi, cnt))


def main():
    a = np.load(f"{D}/bins_dir_twostage_phys_16000.npz")
    b = np.load(f"{D}/bins_dir_cut_filter_scratch_s0_16000.npz")
    t = np.load(f"{D}/track_len_16000.npz")
    assert np.array_equal(a["idx"], b["idx"]) and np.array_equal(a["idx"], t["idx"])
    ln, cut = t["len_true"], a["cut"].astype(bool)

    fig, ax = plt.subplots(figsize=(9.0, 6.0), facecolor=SURFACE)
    series = ((a["err"], DEEP, "обучение на всех событиях", "-"),
              (b["err"], TERRA, "обучение только на событиях ката", "--"))
    for err, col, lab, ls in series:
        m = cut & np.isfinite(err)
        x, med, lo, hi, n = binned(ln, err, m)
        ax.fill_between(x, lo, hi, color=col, alpha=0.18, lw=0)
        ax.plot(x, med, ls, color=col, lw=2.8, marker="o", ms=7, label=lab, zorder=3)
        print(f"{lab}: " + ", ".join(f"{xi:.0f} м {mi:.2f}° [{l:.2f};{h:.2f}] n={ni}"
                                     for xi, mi, l, h, ni in zip(x, med, lo, hi, n)))
    # строка с числом событий в корзине — подписана слева, иначе читается как набор чисел ниоткуда
    x, _, _, _, n = binned(ln, a["err"], cut & np.isfinite(a["err"]))
    ax.annotate("событий в корзине", (0.0, 1.0), xycoords="axes fraction", xytext=(0, -2),
                textcoords="offset points", ha="left", va="top", fontsize=9.5, color=MUTED)
    for xi, ni in zip(x, n):
        ax.annotate(f"{ni}", (xi, 0.885), xycoords=("data", "axes fraction"),
                    ha="center", va="top", fontsize=9.5, color=MUTED)

    ax.set_xlabel("длина трека, м", color=INK2)
    ax.set_ylabel("медиана угловой ошибки, градусы", color=INK2)
    ax.set_yscale("log"); ax.set_yticks([1, 2, 5, 10, 20])
    ax.set_yticklabels(["1", "2", "5", "10", "20"])
    ax.set_ylim(0.8, 70); ax.set_xlim(90, 540)
    ax.set_facecolor(SURFACE); ax.grid(axis="y", color=GRID, lw=0.9); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2)

    fig.legend(handles=[Line2D([], [], color=DEEP, lw=2.8, marker="o", ms=7,
                               label="обучение на всех событиях"),
                        Line2D([], [], color=TERRA, lw=2.8, ls="--", marker="o", ms=7,
                               label="обучение только на событиях ката")],
               loc="upper left", bbox_to_anchor=(0.012, 0.895), ncol=1, frameon=False,
               fontsize=12.5, handlelength=2.6, labelcolor=INK2)
    fig.suptitle("Обучение только на событиях ката хуже на всех длинах трека", fontsize=17,
                 color=INK, x=0.012, ha="left", y=0.995)
    fig.text(0.012, 0.935, "обе сети: фильтр хитов, с нуля; оценка одна и та же — события ката 8:2",
             fontsize=12.5, color=MUTED, ha="left")
    fig.text(0.012, 0.015,
             "Полоса — 68-процентный доверительный интервал медианы (бутстреп).\n"
             "16 000 событий val, события у обеих сетей совпадают событие в событие.",
             ha="left", color=MUTED, fontsize=10.5)
    fig.tight_layout(rect=(0, 0.155, 1, 0.80))
    fig.savefig(f"{OUT}/ошибка_от_длины_кат_против_всего.png", bbox_inches="tight")
    print("сохранено:", f"{OUT}/ошибка_от_длины_кат_против_всего.png")


if __name__ == "__main__":
    main()
