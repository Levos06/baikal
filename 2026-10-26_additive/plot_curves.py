"""Кривые обучения серии добавлений: медиана на val (события ката) по эпохам.

Зачем: три разных добавления сошлись к 1.7°, база — к 2.5°. Вопрос, который решает картинка: база
отстаёт с самого начала или просто сходится медленнее и 818 эпох ей мало? Первое — надстройки выводят
на дно, второе — они просто ускоряют сходимость, и число «вклад 0.8°» надо называть иначе.

Столбец 7 лога — v['med'], медиана на val-выборке 4800 событий; data_dir у всех прогонов серии —
нарезанные шарды ката, поэтому это и есть медиана в кате, та же величина, что в итоговой таблице.
Запуск: ~/.venvs/pg/bin/python plot_curves.py
"""
import sys

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

sys.path.insert(0, "/Users/levossadtchi/baikal/scripts")
from baikal_style import PALETTE, INK, INK2, MUTED, GRID, AXIS, SURFACE  # noqa: E402

HERE = "/Users/levossadtchi/baikal/2026-10-26_additive"
DEEP, LAKE, SHALLOW, TERRA, SAND, ICE = PALETTE
mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "figure.dpi": 160,
                     "savefig.dpi": 160, "savefig.facecolor": SURFACE})

RUNS = [
    ("add_base_s1",       "база, зерно 1",            MUTED, 2.0, "-"),
    ("add_base_s0",       "база, зерно 0",            MUTED, 1.2, "--"),
    ("add_softfilter_s0", "+ мягкий порог фильтра",   SAND,  2.0, "-"),
    ("add_aux_s0",        "+ вспомогательная потеря", LAKE,  2.0, "-"),
    ("add_sigma_s0",      "+ голова σ",               TERRA, 2.0, "-"),
    ("add_init_s0",       "+ старт с весов",          SHALLOW, 2.0, "-"),
    ("add_aux_sigma_s0",  "+ обе первые сразу",       DEEP,  2.4, "-"),
]

fig, ax = plt.subplots(figsize=(7.8, 4.8), facecolor=SURFACE)
for tag, lab, col, lw, ls in RUNS:
    y = np.loadtxt(f"{HERE}/curves/{tag}.txt")
    if y.size < 50:
        continue
    ax.plot(np.arange(1, len(y) + 1), y, ls, color=col, lw=lw, label=f"{lab} — {y[-1]:.2f}°")

ax.set_facecolor(SURFACE)
ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
for s in ("left", "bottom"):
    ax.spines[s].set_color(AXIS)
ax.tick_params(colors=INK2, labelsize=10)
ax.set_xlabel("эпоха", color=INK2)
ax.set_ylabel("медиана угловой ошибки в кате, градусы", color=INK2)
ax.set_title("Серия добавлений: кривые обучения", color=INK, fontsize=12.5, pad=10)
ax.set_yscale("log"); ax.set_ylim(1.4, 12)
ax.set_yticks([1.5, 2, 3, 4, 6, 9, 12]); ax.set_yticklabels(["1.5", "2", "3", "4", "6", "9", "12"])
ax.set_xlim(0, 830)
ax.legend(frameon=False, fontsize=9.5, loc="upper right")
fig.text(0.5, 0.005, "Подпись у каждой кривой — значение на последней посчитанной эпохе. "
                     "Шаг обучения у всех затухает 1e-3 → 1e-5 к 818-й эпохе.",
         ha="center", color=MUTED, fontsize=9)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(f"{HERE}/curves_additive.png", bbox_inches="tight")
print("готово: curves_additive.png")
for tag, lab, *_ in RUNS:
    y = np.loadtxt(f"{HERE}/curves/{tag}.txt")
    if y.size < 50:
        continue
    tail = y[-50:]
    print(f"  {lab:28s} эпох {len(y):4d}  конец {y[-1]:.3f}°  падение за последние 50 эпох "
          f"{tail[0] - tail[-1]:+.3f}°")
