"""Угловое разрешение от длины трека, два зерна лучшей ступени — просьба Ивана Вячеславовича
08.11.2026 («как зависит угловое разрешение от длины трека для лучшей сети?»).

Отличие от рисунков 06.11: кривая построена не по одному прогону, а по двум зёрнам одной и той же
ступени (`best_lad_trc_s0.pt` 1.187° и `best_lad_trc_s1.pt` 1.192°). Полоса у каждой кривой — это
**разброс между зёрнами**, то есть видно, что в кривой свойство сети, а что свойство прогона.
Оговорка карточки 06.11 («разброс корзины по зерну не измерен») этим снимается.

Выборка — вся валидация data_direction_cutnet (23 891 событие), а не фиксированные 4800: вопрос про
хвост до 500 м, а на 4800 событиях длиннее 500 м всего 42 события. Числа этой выборки в таблицы
лестницы не подставлять.

Скрипты 06.11 не правлены, это отдельный файл в своей папке.
Запуск: ~/.venvs/pg/bin/python plot_length_two_seeds.py
"""
import sys

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

sys.path.insert(0, "/Users/levossadtchi/baikal/scripts")
from baikal_style import PALETTE, INK, INK2, MUTED, GRID, AXIS, SURFACE  # noqa: E402

HERE = "/Users/levossadtchi/baikal/2026-11-08_track_length_two_seeds"
DUMPS = (f"/Users/levossadtchi/baikal/2026-11-06_track_length_best/breakdown_lad_trc_s0_allval.npz",
         f"{HERE}/breakdown_lad_trc_s1_allval.npz")
DEEP, LAKE, SHALLOW, TERRA, SAND, ICE = PALETTE
EDGES = np.array([60, 90, 110, 130, 150, 175, 200, 230, 270, 320, 380, 450, 520, 620])
MIN_N = 50   # поднят с 20 после счёта: корзина из 23 событий разошлась между зёрнами на 31 %
TYPES = ((0, "nuatm"), (1, "nue2"))

mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12.5, "figure.dpi": 170,
                     "savefig.dpi": 170, "savefig.facecolor": SURFACE})


def binned(length, err, mask):
    """медиана и 68-процентная квантиль по корзинам фиксированной ширины"""
    ln, ev = length[mask], err[mask]
    x, med, q68, n, lo, hi = [], [], [], [], [], []
    for a, b in zip(EDGES[:-1], EDGES[1:]):
        m = (ln >= a) & (ln < b)
        k = int(m.sum())
        if k < MIN_N:
            continue
        v = ev[m]
        x.append(float(np.median(ln[m])))
        med.append(float(np.median(v)))
        q68.append(float(np.quantile(v, 0.68)))
        n.append(k)
        lo.append(a)
        hi.append(b)
    return (np.array(x), np.array(med), np.array(q68), np.array(n),
            np.array(lo, float), np.array(hi, float))


def main():
    ds = [np.load(p) for p in DUMPS]

    # --- проверки состоятельности раньше любых выводов ---
    assert np.array_equal(ds[0]["eid"], ds[1]["eid"]), "дампы по разным событиям — сравнивать нельзя"
    assert np.allclose(ds[0]["length"], ds[1]["length"]), "длины разошлись"
    for p, d in zip(DUMPS, ds):
        print(f"{p.split('/')[-1]}: событий {len(d['err'])}, медиана по всему дампу "
              f"{np.median(d['err']):.3f}°")

    lng, typ = ds[0]["length"], ds[0]["typ"]
    fig = plt.figure(figsize=(13.8, 7.8), facecolor=SURFACE)
    axes = [fig.add_axes((0.065, 0.265, 0.400, 0.480)),
            fig.add_axes((0.565, 0.265, 0.400, 0.480))]

    table = {}
    for ax, (tv, tname) in zip(axes, TYPES):
        sel = typ == tv
        res = [binned(lng, d["err"], sel) for d in ds]
        x = res[0][0]
        assert np.allclose(res[0][0], res[1][0]), "корзины разошлись"
        med = np.vstack([r[1] for r in res])
        q68 = np.vstack([r[2] for r in res])
        n = res[0][3]
        table[tname] = (res[0][4], res[0][5], x, n, med, q68)

        # полоса между зёрнами + центральная линия: ширина полосы и есть воспроизводимость
        ax.fill_between(x, q68.min(0), q68.max(0), color=TERRA, alpha=0.30, lw=0)
        ax.fill_between(x, med.min(0), med.max(0), color=DEEP, alpha=0.30, lw=0)
        ax.plot(x, q68.mean(0), "--", color=TERRA, lw=2.0, marker="s", ms=5.0, zorder=3)
        ax.plot(x, med.mean(0), "-", color=DEEP, lw=2.8, marker="o", ms=6.5, zorder=4)

        for xi, ni in zip(x, n):
            ax.annotate(f"{int(ni)}", (xi, 0.985), xycoords=("data", "axes fraction"),
                        ha="center", va="top", fontsize=8.6, color=MUTED, rotation=90)

        fig.text(ax.get_position().x0, 0.778, f"{tname} — {int(sel.sum())} событий",
                 fontsize=15, color=INK, ha="left", va="bottom")
        ax.set_xlabel("длина трека, м", color=INK2, labelpad=8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks([80, 100, 150, 200, 300, 400, 500, 600])
        ax.set_xticklabels(["80", "100", "150", "200", "300", "400", "500", "600"])
        ax.set_yticks([0.2, 0.3, 0.5, 1, 2, 3, 5, 10, 20])
        ax.set_yticklabels(["0.2", "0.3", "0.5", "1", "2", "3", "5", "10", "20"])
        ax.set_xlim(62, 680)
        ax.set_ylim(0.21, 46)
        ax.set_facecolor(SURFACE)
        ax.grid(axis="y", color=GRID, lw=0.9)
        ax.set_axisbelow(True)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        for s_ in ("left", "bottom"):
            ax.spines[s_].set_color(AXIS)
        ax.tick_params(colors=INK2)
    axes[0].set_ylabel("угловая ошибка, градусы", color=INK2, labelpad=8)

    # --- общая легенда одной строкой под подзаголовком ---
    fig.text(0.065, 0.962, "Точность направления определяется длиной трека", fontsize=20,
             color=INK, ha="left", va="top")
    fig.text(0.065, 0.916, "лучшая ступень лестницы, два зерна: 1.220 и 1.218° по этой выборке",
             fontsize=12.5, color=MUTED, ha="left", va="top")
    fig.text(0.065, 0.878, "длина трека = максимальное расстояние между сигнальными ОМ в событии",
             fontsize=12.5, color=MUTED, ha="left", va="top")

    ax0 = fig.add_axes((0.065, 0.822, 0.750, 0.030))
    ax0.set_axis_off()
    ax0.set_xlim(0, 1)
    ax0.set_ylim(0, 1)
    ax0.plot([0.000, 0.035], [0.5, 0.5], "-", color=DEEP, lw=2.8, marker="o", ms=6.5,
             markevery=[1], clip_on=False)
    ax0.text(0.046, 0.5, "медиана", va="center", ha="left", color=INK2, fontsize=12.5)
    ax0.plot([0.140, 0.175], [0.5, 0.5], "--", color=TERRA, lw=2.0, marker="s", ms=5.0,
             markevery=[1], clip_on=False)
    ax0.text(0.186, 0.5, "68-процентная квантиль", va="center", ha="left", color=INK2,
             fontsize=12.5)
    ax0.text(0.440, 0.5, "ширина полосы = расхождение двух зёрен", va="center", ha="left",
             color=MUTED, fontsize=12.5)

    fig.text(0.065, 0.165,
             "Вся валидация data_direction_cutnet, 23 891 событие; кат 8:2 по предсказанию сети "
             "сигнал/шум (> 8 хитов с p > 0.5 не менее чем на 2 гирляндах).\n"
             "Границы корзин фиксированы, поэтому наполнение разное: числа наверху — сколько "
             "событий в корзине; корзины меньше 50 событий не показаны.\n"
             "Длина считается по истинным сигнальным ОМ до фильтра хитов, ошибка — после фильтра, "
             "как сеть и обучалась.\n"
             "Сеть: петля L2×N3 (2.1 млн параметров), признаки v2.3, старт с весов сети "
             "направления на полном наборе, 3272 эпохи; зёрна 0 и 1.",
             ha="left", va="top", color=MUTED, fontsize=10, linespacing=1.65)

    out = f"{HERE}/разрешение_от_длины_двa_зерна.png"
    fig.savefig(out)
    print("сохранено:", out)

    for tname, (lo, hi, x, n, med, q68) in table.items():
        print(f"\n=== {tname}")
        print(f"{'интервал, м':>14} {'м длины':>8} {'событий':>8} "
              f"{'мед s0':>8} {'мед s1':>8} {'расх,%':>7} {'68 s0':>7} {'68 s1':>7}")
        for i in range(len(x)):
            d = abs(med[1, i] - med[0, i]) / med[0, i] * 100
            print(f"{lo[i]:6.0f}–{hi[i]:<7.0f} {x[i]:8.0f} {int(n[i]):8d} "
                  f"{med[0, i]:8.3f} {med[1, i]:8.3f} {d:7.1f} {q68[0, i]:7.3f} {q68[1, i]:7.3f}")


if __name__ == "__main__":
    main()
