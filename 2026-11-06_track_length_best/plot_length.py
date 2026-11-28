"""Угловое разрешение от длины трека на лучшей сети: медиана и 68 % — просьба Ивана Вячеславовича 06.11.

Лучшая сеть — `best_lad_trc_s0.pt`, ступень 11 лестницы (перенос + вспомогательная потеря по хитам +
голова σ, четверной бюджет 3272 эпохи), медиана 1.187° на фиксированной выборке 4800 событий val
`data_direction_cutnet`. Дамп по событиям посчитан скриптом лестницы `eval_breakdown.py` без правок.

Корзины — равнонаполненные квантили ВНУТРИ каждого типа: при логарифмической зависимости фиксированные
границы дают то пустые корзины, то переполненные. Точка ставится в медиану длины своей корзины.
Корзина меньше MIN_N событий не рисуется.

Запуск: ~/.venvs/pg/bin/python plot_length.py
"""
import sys

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, "/Users/levossadtchi/baikal/scripts")
from baikal_style import PALETTE, INK, INK2, MUTED, GRID, AXIS, SURFACE  # noqa: E402

HERE = "/Users/levossadtchi/baikal/2026-11-06_track_length_best"
DUMP = f"{HERE}/breakdown_lad_trc_s0.npz"
DEEP, LAKE, SHALLOW, TERRA, SAND, ICE = PALETTE
NBIN = {0: 6, 1: 8}          # корзин по типу: у nuatm событий в 4.4 раза меньше
MIN_N = 20
BOOTS = 2000
RNG = np.random.default_rng(0)

mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "figure.dpi": 170,
                     "savefig.dpi": 170, "savefig.facecolor": SURFACE})


def binned(length, err, mask, nbin):
    """Медиана, её бутстреп-интервал и 68-процентная квантиль по равнонаполненным корзинам длины."""
    ln, ev = length[mask], err[mask]
    edges = np.quantile(ln, np.linspace(0, 1, nbin + 1))
    edges[-1] = np.nextafter(edges[-1], np.inf)
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (ln >= a) & (ln < b)
        n = int(m.sum())
        if n < MIN_N:
            continue
        v = ev[m]
        bs = np.median(RNG.choice(v, size=(BOOTS, n), replace=True), axis=1)
        out.append((float(np.median(ln[m])), float(np.median(v)),
                    float(np.percentile(bs, 16)), float(np.percentile(bs, 84)),
                    float(np.quantile(v, 0.68)), n, float(a), float(b)))
    return np.array(out).T


def panel(ax, x, med, lo, hi, q68, n, title, total):
    ax.fill_between(x, lo, hi, color=DEEP, alpha=0.20, lw=0)
    ax.plot(x, q68, "--", color=TERRA, lw=2.0, marker="s", ms=5.5, zorder=3)
    ax.plot(x, med, "-", color=DEEP, lw=3.0, marker="o", ms=7, zorder=4)
    # число событий в корзинах не подписывается у каждой точки: корзины равнонаполненные,
    # число одно и то же, и шесть одинаковых чисел в ряд — это мусор на графике
    ax.set_title(f"{title} — {total} событий, по {int(n[0])} в корзине",
                 color=INK, fontsize=15, pad=8, loc="left")
    ax.set_xlabel("длина трека, м", color=INK2)
    ax.set_yscale("log")
    ax.set_yticks([0.3, 0.5, 1, 2, 3, 5, 10, 20])
    ax.set_yticklabels(["0.3", "0.5", "1", "2", "3", "5", "10", "20"])
    ax.set_ylim(0.3, 22)
    ax.set_xscale("log")
    ax.set_xticks([80, 100, 150, 200, 300, 400])
    ax.set_xticklabels(["80", "100", "150", "200", "300", "400"])
    ax.set_xlim(72, 470)
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, lw=0.9)
    ax.set_axisbelow(True)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    for s_ in ("left", "bottom"):
        ax.spines[s_].set_color(AXIS)
    ax.tick_params(colors=INK2)


def main():
    d = np.load(DUMP)
    err, lng, typ = d["err"], d["length"], d["typ"]
    assert abs(float(np.median(err)) - 1.187) < 0.005, "дамп не той сети: медиана не 1.187°"

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 6.4), sharey=True, facecolor=SURFACE)
    rows = {}
    for ax, (k, name) in zip(axes, ((0, "nuatm"), (1, "nue2"))):
        m = typ == k
        x, med, lo, hi, q68, n, a, b = binned(lng, err, m, NBIN[k])
        panel(ax, x, med, lo, hi, q68, n, name, int(m.sum()))
        rows[name] = (x, med, lo, hi, q68, n, a, b)
    axes[0].set_ylabel("угловая ошибка, градусы", color=INK2)

    fig.legend(handles=[Line2D([], [], color=DEEP, lw=3.0, marker="o", ms=7, label="медиана"),
                        Line2D([], [], color=TERRA, ls="--", lw=2.0, marker="s", ms=5.5,
                               label="68-процентная квантиль")],
               loc="upper left", bbox_to_anchor=(0.012, 0.876), ncol=2, frameon=False,
               fontsize=12.5, handlelength=2.6, columnspacing=2.4, labelcolor=INK2)
    fig.suptitle("Точность направления определяется длиной трека", fontsize=18, color=INK,
                 x=0.012, ha="left", y=0.995)
    fig.text(0.012, 0.918, "лучшая сеть, медиана по выборке 1.19°; длина трека = максимальное "
                           "расстояние между сигнальными ОМ в событии", fontsize=13, color=MUTED,
             ha="left")
    fig.text(0.012, 0.012,
             "Выборка: 4800 событий val, кат 8:2 по предсказанию сети сигнал/шум (> 8 хитов с p > 0.5 "
             "не менее чем на 2 гирляндах);\n"
             "на этой же выборке меряются все прогоны проекта. Корзины равнонаполненные, по квантилям "
             "длины внутри типа; точка —\n"
             "в медиане длины корзины. Полоса — 68-процентный "
             "бутстреп-интервал медианы.\n"
             "Длина считается по истинным сигнальным ОМ до фильтра хитов, ошибка — после фильтра, как "
             "сеть и обучалась.\n"
             "Сеть: петля L2×N3 (2.1 млн параметров), признаки v2.3, обучение на событиях ката со "
             "вспомогательной потерей\n"
             "сигнал/шум по хитам и головой σ, старт с весов сети направления, обученной на полном "
             "наборе, 3272 эпохи.",
             ha="left", color=MUTED, fontsize=10.5)
    fig.tight_layout(rect=(0, 0.22, 1, 0.845))
    out = f"{HERE}/разрешение_от_длины_трека.png"
    fig.savefig(out, bbox_inches="tight")
    print("сохранено:", out)

    for name, (x, med, lo, hi, q68, n, a, b) in rows.items():
        print(f"\n{name}:")
        print(f"{'интервал, м':>16} {'медиана длины':>14} {'событий':>8} {'медиана°':>9} "
              f"{'интервал медианы':>18} {'68 %°':>7}")
        for i in range(len(x)):
            print(f"{a[i]:7.0f}–{b[i]:<8.0f} {x[i]:14.0f} {int(n[i]):8d} {med[i]:9.3f} "
                  f"{f'[{lo[i]:.3f}; {hi[i]:.3f}]':>18} {q68[i]:7.3f}")


if __name__ == "__main__":
    main()
