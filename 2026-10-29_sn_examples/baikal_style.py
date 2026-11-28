"""Стиль графиков проекта Байкал — палитра «Сумерки над водой» (выбрал Лев, 15.10.2026).

Все графики проекта берут цвета отсюда, а не пишут hex руками. Палитра строилась в OKLCH:
три синих одной насыщенности на трёх ступенях светлоты и три приглушённых тёплых акцента.
Различимость для обычного зрения проверена валидатором dataviz (все соседние пары ΔE ≥ 15).
Различимость для дальтоников по решению Льва не учитывается.

Фирменную бирюзу AIRI (#2FBEAD, #005A60, #3DEBCB) здесь не использовать — она только для AIRI.
"""
import matplotlib.pyplot as plt

# порядок слотов фиксирован: серия получает цвет по своему смыслу, а не по номеру в списке
PALETTE = ["#334565",   # 1 сумеречный синий — главная серия
           "#4A74A4",   # 2 вода
           "#69ACC6",   # 3 светлая вода
           "#C97152",   # 4 терракота — акцент
           "#DBB06B",   # 5 песок — второй акцент
           "#BBDBE1"]   # 6 лёд — фон, полосы, заливки

# роли для типичного графика с тремя сериями: тёплый против холодного читается лучше трёх синих
MAIN, SECOND, THIRD = PALETTE[0], PALETTE[3], PALETTE[2]
ACCENT = PALETTE[3]

INK, INK2, MUTED = "#161616", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e6e5e1", "#c3c2b7", "#fcfcfb"


def setup(ax, fig=None):
    """Оформление осей: шрифт с кириллицей, горизонтальная сетка, без верхней и правой рамки."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    if fig is not None:
        fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)
