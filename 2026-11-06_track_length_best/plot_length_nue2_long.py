"""nue2, разрешение от длины трека до 600 м — вторая просьба Ивана Вячеславовича 06.11 в тг:
«А до района 500 метров можно протянуть? Интересно посмотреть там, в том числе. Только nue2.»

Отличие от `plot_length.py` (первая просьба того же дня): считаем не по фиксированной выборке
4800 событий, а по **всей** валидации `data_direction_cutnet` — 23 891 событие. На 4800 событиях
длиннее 500 м было всего 42 события nue2, этого мало даже на одну корзину. Фиксированная выборка
нужна, чтобы прогоны были сравнимы между собой; здесь ничего не сравнивается с другими прогонами,
поэтому берём всё, что есть, и честно пишем на графике, что выборка другая.

Корзины с **фиксированными** границами (не равнонаполненные): равнонаполненные склеивают весь
хвост длиннее 280 м в одну корзину, а вопрос как раз про хвост. Число событий в корзине разное,
и подписано строкой наверху; предел оси y поднят, чтобы строка не упиралась в кривую.

Запуск: ~/.venvs/pg/bin/python plot_length_nue2_long.py
"""
import sys

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, "/Users/levossadtchi/baikal/scripts")
from baikal_style import PALETTE, INK, INK2, MUTED, GRID, AXIS, SURFACE  # noqa: E402

HERE = "/Users/levossadtchi/baikal/2026-11-06_track_length_best"
DUMP = f"{HERE}/breakdown_lad_trc_s0_allval.npz"
DEEP, LAKE, SHALLOW, TERRA, SAND, ICE = PALETTE
EDGES = np.array([60, 90, 110, 130, 150, 175, 200, 230, 270, 320, 380, 450, 520, 620])
MIN_N = 20
BOOTS = 2000
RNG = np.random.default_rng(0)

mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12.5, "figure.dpi": 170,
                     "savefig.dpi": 170, "savefig.facecolor": SURFACE})


def binned(length, err, mask):
    ln, ev = length[mask], err[mask]
    rows, kept_edges = [], []
    for a, b in zip(EDGES[:-1], EDGES[1:]):
        m = (ln >= a) & (ln < b)
        n = int(m.sum())
        if n < MIN_N:
            continue
        v = ev[m]
        bs = np.median(RNG.choice(v, size=(BOOTS, n), replace=True), axis=1)
        bs68 = np.quantile(RNG.choice(v, size=(BOOTS, n), replace=True), 0.68, axis=1)
        rows.append((float(np.median(ln[m])), float(np.median(v)),
                     float(np.percentile(bs, 16)), float(np.percentile(bs, 84)),
                     float(np.quantile(v, 0.68)),
                     float(np.percentile(bs68, 16)), float(np.percentile(bs68, 84)), n))
        kept_edges.append((a, b))
    return np.array(rows).T, np.array(kept_edges, dtype=float)


def main():
    d = np.load(DUMP)
    err, lng, typ = d["err"], d["length"], d["typ"]
    sel = typ == 1
    (x, med, mlo, mhi, q68, qlo, qhi, n), ed = binned(lng, err, sel)

    fig = plt.figure(figsize=(10.6, 7.2), facecolor=SURFACE)
    ax = fig.add_axes((0.085, 0.255, 0.900, 0.545))

    # --- сам график ---
    ax.fill_between(x, qlo, qhi, color=TERRA, alpha=0.16, lw=0)
    ax.fill_between(x, mlo, mhi, color=DEEP, alpha=0.22, lw=0)
    ax.plot(x, q68, "--", color=TERRA, lw=2.0, marker="s", ms=5.5, zorder=3,
            label="68-процентная квантиль")
    ax.plot(x, med, "-", color=DEEP, lw=3.0, marker="o", ms=7, zorder=4, label="медиана")

    # число событий в корзине — ровной строкой наверху. Верхний предел оси поднят так, чтобы
    # между строкой и самой высокой точкой кривой оставался зазор: 06.11 подписи упирались в кривую.
    for xi, ni in zip(x, n):
        ax.annotate(f"{int(ni)}", (xi, 0.965), xycoords=("data", "axes fraction"),
                    ha="center", va="top", fontsize=9.5, color=MUTED)

    ax.set_xlabel("длина трека, м", color=INK2, labelpad=8)
    ax.set_ylabel("угловая ошибка, градусы", color=INK2, labelpad=8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([80, 100, 150, 200, 300, 400, 500, 600])
    ax.set_xticklabels(["80", "100", "150", "200", "300", "400", "500", "600"])
    ax.set_yticks([0.2, 0.3, 0.5, 1, 2, 3, 5, 10, 20])
    ax.set_yticklabels(["0.2", "0.3", "0.5", "1", "2", "3", "5", "10", "20"])
    ax.set_xlim(62, 660)
    ax.set_ylim(0.21, 34)
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, lw=0.9)
    ax.set_axisbelow(True)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    for s_ in ("left", "bottom"):
        ax.spines[s_].set_color(AXIS)
    ax.tick_params(colors=INK2)

    leg = ax.legend(loc="lower left", frameon=False, fontsize=12.5, handlelength=2.6,
                    labelcolor=INK2, borderaxespad=0.8)
    leg.set_zorder(5)

    fig.text(0.085, 0.955, "nue2: разрешение от длины трека", fontsize=19, color=INK, ha="left",
             va="top")
    fig.text(0.085, 0.900, "лучшая сеть; длина трека — максимальное расстояние между сигнальными "
             "ОМ в событии", fontsize=12.5, color=MUTED, ha="left", va="top")
    fig.text(0.085, 0.160,
             "Вся валидация data_direction_cutnet: 19 638 событий nue2, кат 8:2 по предсказанию "
             "сети сигнал/шум.\n"
             "Границы корзин фиксированы, поэтому наполнение разное: числа наверху — сколько "
             "событий в корзине.\n"
             "Корзины меньше 20 событий не показаны. Полосы у кривых — 68-процентные "
             "бутстреп-интервалы.\n"
             "Длина — по истинным сигнальным ОМ до фильтра хитов, ошибка — после. Сеть: петля "
             "L2×N3, признаки v2.3, 3272 эпохи.",
             ha="left", va="top", color=MUTED, fontsize=10, linespacing=1.6)

    out = f"{HERE}/nue2_разрешение_до_600м.png"
    fig.savefig(out)
    print("сохранено:", out)

    print(f"{'интервал, м':>14} {'медиана длины':>14} {'событий':>8} {'медиана°':>9} {'68 %°':>8}")
    for i in range(len(x)):
        print(f"{ed[i, 0]:6.0f}–{ed[i, 1]:<7.0f} {x[i]:14.0f} {int(n[i]):8d} {med[i]:9.3f} "
              f"{q68[i]:8.3f}")


if __name__ == "__main__":
    main()
