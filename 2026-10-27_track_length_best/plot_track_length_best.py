"""Угловая ошибка от длины трека на ЛУЧШЕЙ сети (27.10), в виде для презентации.

Поручение Ивана Вячеславовича (встреча 23.10): «зависимость ошибки от длины трека — максимального
расстояния между сигнальными ОМ», отдельно по типам, к вторнику 27.10, в презентационном виде.

Первая презентационная версия (24.10, `2026-10-23_metrics_for_ivan/plot_track_length.py`) считана с сети
мягкого фильтра — 2.5° в кате. За 25–27.10 сеть стала лучше: кат при обучении плюс вспомогательная потеря
и голова σ дают 1.66° в кате на этих же 16 000 событиях. Отдавать на презентацию график со старой сети
значит занижать собственный результат, поэтому график пересчитан. Тот скрипт не правится, это его копия.

Что изменено против версии 24.10 и почему:
- **кривая «все события» убрана.** Новая сеть обучена на кат-шардах и вне ката ничего не видела, так что
  её ошибка там не характеризует ни сеть, ни метод. Вместо этого вторая кривая — **прежняя сеть в кате**,
  то есть на панели видно, сколько добавили за три дня, при одинаковых корзинах и одинаковых событиях
  (кат задан разметкой МК, поэтому состав корзин у обеих сетей совпадает до события);
- остальное как было: бутстреп-интервал медианы, корзины меньше 20 событий не рисуются, число событий
  строкой наверху, крупные шрифты под проектор.

Данные: data/metrics_add_sigma_s0.npz (сеть 27.10) и data/metrics_2026-10-23.npz (сеть 24.10),
по 16 000 событий val, одни и те же события.
Запуск: ~/.venvs/pg/bin/python plot_track_length.py
"""
import sys

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, "/Users/levossadtchi/baikal/scripts")
from baikal_style import PALETTE, INK, INK2, MUTED, GRID, AXIS, SURFACE  # noqa: E402

D = "/Users/levossadtchi/baikal/2026-10-27_track_length_best/data"
OUT = "/Users/levossadtchi/baikal/2026-10-27_track_length_best"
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


def panel(ax, data, mask_type, title):
    for (err, ln, cut), col, lab, solid in data:
        x, med, lo, hi, n = binned(ln, err, mask_type & cut)
        if not len(x):
            continue
        ax.fill_between(x, lo, hi, color=col, alpha=0.18, lw=0)
        ax.plot(x, med, "-" if solid else "--", color=col, lw=3.0 if solid else 1.8,
                marker="o" if solid else None, ms=7, label=lab, zorder=3)
        if solid:   # число событий — ровной строкой наверху, чтобы не спорить с кривой
            for xi, ni in zip(x, n):
                ax.annotate(f"{ni}", (xi, 0.97), xycoords=("data", "axes fraction"),
                            ha="center", va="top", fontsize=9.5, color=MUTED)
    ax.set_title(title, color=INK, fontsize=15, pad=8, loc="left")
    ax.set_xlabel("длина трека, м", color=INK2)
    ax.set_yscale("log")
    ax.set_yticks([0.5, 1, 2, 3, 5, 10, 20])
    ax.set_yticklabels(["0.5", "1", "2", "3", "5", "10", "20"])
    ax.set_ylim(0.42, 26)
    ax.set_xlim(60, 540)
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, lw=0.9)
    ax.set_axisbelow(True)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    for s_ in ("left", "bottom"):
        ax.spines[s_].set_color(AXIS)
    ax.tick_params(colors=INK2)


def main():
    new = np.load(f"{D}/metrics_add_sigma_s0.npz")
    old = np.load(f"{D}/metrics_2026-10-23.npz")

    def unpack(d):
        return d["err"], d["len_true"], d["cut"].astype(bool) & np.isfinite(d["err"])

    med_new = np.median(new["err"][unpack(new)[2]])
    med_old = np.median(old["err"][unpack(old)[2]])
    series = [(unpack(old), SHALLOW, f"сеть 24.10 — {med_old:.2f}° в кате", False),
              (unpack(new), DEEP, f"сеть 27.10 — {med_new:.2f}° в кате", True)]
    typ = new["typ"]
    assert (typ == old["typ"]).all(), "дампы по разным событиям, сравнивать нельзя"

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 6.4), sharey=True, facecolor=SURFACE)
    panel(axes[0], series, typ == 0, "nuatm — атмосферные мюонные нейтрино")
    panel(axes[1], series, typ == 1, "nue2 — электронные нейтрино")
    axes[0].set_ylabel("медиана угловой ошибки, градусы", color=INK2)

    fig.legend(handles=[Line2D([], [], color=SHALLOW, ls="--", lw=1.8, label=series[0][2]),
                        Line2D([], [], color=DEEP, lw=3.0, marker="o", ms=7, label=series[1][2])],
               loc="upper left", bbox_to_anchor=(0.012, 0.878), ncol=2, frameon=False,
               fontsize=12.5, handlelength=2.6, columnspacing=2.4, labelcolor=INK2)
    fig.suptitle("Точность направления определяется длиной трека", fontsize=18, color=INK,
                 x=0.012, ha="left", y=0.995)
    fig.text(0.012, 0.918, "длина трека = максимальное расстояние между сигнальными ОМ события; "
                           "показаны только события ката 8:2", fontsize=13, color=MUTED, ha="left")
    fig.text(0.012, 0.012,
             "Полоса — 68-процентный доверительный интервал медианы (бутстреп); серым наверху — число\n"
             "событий в корзине; корзины меньше 20 событий не показаны. Одни и те же 16 000 событий val:\n"
             "кат 8:2 задан разметкой МК, поэтому корзины у обеих сетей совпадают с точностью до единиц\n"
             "событий — расходятся лишь те, где одна из сетей не даёт предсказания вовсе.\n"
             "Сеть 24.10 — петля L2×N3 с мягким фильтром хитов; сеть 27.10 — та же петля, обученная на\n"
             "событиях ката, со вспомогательной потерей по хитам и головой σ.",
             ha="left", color=MUTED, fontsize=10.5)
    fig.tight_layout(rect=(0, 0.20, 1, 0.845))
    fig.savefig(f"{OUT}/error_vs_track_length_best.png", bbox_inches="tight")
    print("сохранено:", f"{OUT}/error_vs_track_length_best.png")

    for k, nm in ((0, "nuatm"), (1, "nue2")):
        for (err, ln, cut), _, lab, _ in series:
            x, med, lo, hi, n = binned(ln, err, (typ == k) & cut)
            print(f"{nm}, {lab}:", ", ".join(f"{xi:.0f} м {mi:.2f}° [{l:.2f};{h:.2f}] n={ni}"
                                             for xi, mi, l, h, ni in zip(x, med, lo, hi, n)))


if __name__ == "__main__":
    main()
