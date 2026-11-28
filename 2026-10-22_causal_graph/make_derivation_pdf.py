"""Вывод условия причинности пары хитов — PDF со схемами (для Льва, 22.10.2026).

Четыре страницы: геометрия трека и черенковского света → переход к паре хитов → почему условие точное
и как оно вложено в световой конус → числа. Палитра проекта («Сумерки над водой», scripts/baikal_style.py).
Запуск: ~/.venvs/pg/bin/python make_derivation_pdf.py [путь к pdf]
"""
import sys
import re
import textwrap

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Arc, FancyArrowPatch

OUT = sys.argv[1] if len(sys.argv) > 1 else "/Users/levossadtchi/baikal/2026-10-22_causal_graph/вывод_условия.pdf"
MAIN, WATER, LIGHT = "#334565", "#4A74A4", "#69ACC6"
TERRA, SAND, ICE = "#C97152", "#DBB06B", "#BBDBE1"
INK, INK2, MUTED = "#161616", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e6e5e1", "#c3c2b7", "#fcfcfb"
A4 = (8.27, 11.69)
NG = 1.37
K = np.sqrt(NG ** 2 - 1)
TH_C = np.degrees(np.arccos(1 / NG))

mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "mathtext.fontset": "dejavusans",
                     "pdf.fonttype": 42})


def page(pdf, title, sub=None):
    fig = plt.figure(figsize=A4)
    fig.patch.set_facecolor(SURFACE)
    fig.text(0.08, 0.955, title, size=19, color=INK, weight="bold", va="top")
    if sub:
        fig.text(0.08, 0.925, sub, size=11.5, color=MUTED, va="top")
    fig.lines.append(plt.Line2D([0.08, 0.92], [0.908, 0.908], color=ICE, lw=2, transform=fig.transFigure))
    return fig


def lines_h(n, size=11):
    """Высота n строк в долях страницы: кегль × межстрочный 1.6, страница 11.69 дюйма."""
    return n * size * 1.6 / 72 / A4[1]


def body(fig, y, text, size=10.5, color=INK2, x=0.08, width=76, indent="", gap=0.7, **kw):
    """Текст абзацами с переносом по ширине. Формулы в $...$ не разрываются: на время переноса
    пробелы внутри них подменяются, иначе textwrap рвёт $a = n\\cdot\\Delta r$ посередине."""
    out = []
    for par in text.split("\n\n"):
        par = re.sub(r"\$[^$]*\$", lambda m: m.group(0).replace(" ", "\x00"), par.replace("\n", " "))
        wrapped = "\n".join(textwrap.wrap(par, width, subsequent_indent=indent))
        out.append(wrapped.replace("\x00", " "))
    txt = "\n\n".join(out)
    fig.text(x, y, txt, size=size, color=color, va="top", ha="left", linespacing=1.6, **kw)
    return y - lines_h(txt.count("\n") + 1 + gap, size)      # курсор под блоком


def formula(fig, y, text, size=14, color=INK, gap=1.1, box=False):
    if box:
        fig.patches.append(plt.Rectangle((0.09, y - lines_h(1.55, size)), 0.82, lines_h(2.0, size),
                                         transform=fig.transFigure, facecolor=ICE, edgecolor="none",
                                         alpha=0.55, zorder=0))
    fig.text(0.5, y, text, size=size, color=color, va="top", ha="center")
    return y - lines_h(1.6 + gap, size)


# ───────────────────────────── страница 1: геометрия ─────────────────────────────
def track_axes(fig, rect):
    ax = fig.add_axes(rect); ax.set_facecolor(SURFACE); ax.set_axis_off()
    ax.set_xlim(-0.5, 10.5); ax.set_ylim(-0.3, 5.2); ax.set_aspect("equal")
    n = np.array([1.0, 0.25]) / np.linalg.norm([1.0, 0.25])
    r0 = np.array([0.3, 0.6])
    ax.add_patch(FancyArrowPatch(r0 - n * 0.0, r0 + n * 9.3, arrowstyle="-|>", mutation_scale=16,
                                 color=MAIN, lw=2.2))
    ax.text(*(r0 + n * 9.45), "  $n$", color=MAIN, size=13, va="center", weight="bold")
    ax.plot(*r0, "o", color=MAIN, ms=7)
    ax.text(r0[0] - 0.3, r0[1] + 0.35, "$r_0$ в момент $t_0$", color=MAIN, size=10, ha="right")
    ze = 3.6
    pe = r0 + n * ze
    om = np.array([7.3, 4.3])
    ax.plot(*pe, "o", color=TERRA, ms=7)
    ax.text(pe[0] - 0.75, pe[1] + 0.45, "точка испускания", color=TERRA, size=10, ha="center")
    ax.add_patch(FancyArrowPatch(pe, om, arrowstyle="-|>", mutation_scale=14, color=SAND, lw=2))
    ax.text(*(pe + (om - pe) * 0.52 + np.array([-0.55, 0.15])), "свет, $c/n_g$", color="#9a7530", size=10,
            rotation=np.degrees(np.arctan2(*(om - pe)[::-1])), rotation_mode="anchor")
    ax.plot(*om, "s", color=WATER, ms=10)
    ax.text(om[0] + 0.25, om[1] + 0.1, "ОМ $i$: хит в момент $t_i$", color=WATER, size=10.5, va="center")
    # проекция и перпендикуляр
    zi = float((om - r0) @ n)
    foot = r0 + n * zi
    ax.plot([om[0], foot[0]], [om[1], foot[1]], ls=":", color=MUTED, lw=1.4)
    ax.plot(*foot, "o", color=MUTED, ms=4)
    off = np.array([n[1], -n[0]]) * 0.85   # мерную стрелку уводим перпендикулярно треку, чтобы не лежала на нём
    ax.annotate("", xy=foot + off, xytext=r0 + off, arrowprops=dict(arrowstyle="<->", color=LIGHT, lw=1.4))
    for q in (r0, foot):
        ax.plot([q[0], q[0] + off[0]], [q[1], q[1] + off[1]], color=LIGHT, lw=0.7, ls=":")
    ax.text(*(r0 + n * zi * 0.5 + off + np.array([0.0, -0.45])), "$z_i=(r_i-r_0)\\cdot n$", color=LIGHT,
            size=11, ha="center")
    ax.text(*((om + foot) / 2 + np.array([0.12, 0.0])), "$\\rho_i$", color=MUTED, size=12, va="center")
    a0 = np.degrees(np.arctan2(*n[::-1]))
    a1 = np.degrees(np.arctan2(*(om - pe)[::-1]))
    ax.add_patch(Arc(pe, 2.4, 2.4, angle=0, theta1=a0, theta2=a1, color=TERRA, lw=1.5))
    ax.text(*(pe + np.array([1.05, 0.62])), "$\\theta_c$", color=TERRA, size=13)
    return ax


def page1(pdf):
    fig = page(pdf, "Условие причинности пары хитов",
               "что такое «два хита от одного света», если известно только направление трека")
    y = body(fig, 0.875,
             "Мюон летит по прямой со скоростью $c$ (он релятивистский), а свет, который он рождает, — "
             "со скоростью $c/n_g$ и под строго определённым углом к треку: $\\cos\\theta_c=1/n_g$. "
             f"Для воды $n_g\\approx{NG}$, то есть $\\theta_c\\approx{TH_C:.0f}°$. "
             "Это вся физика, которая нужна.")
    track_axes(fig, [0.06, y - 0.235, 0.88, 0.225])
    y = body(fig, y - 0.25,
             "Время хита складывается из двух частей: пока мюон дойдёт до точки испускания и пока свет "
             "дойдёт оттуда до оптического модуля. Введём координаты вдоль трека и поперёк него — $z_i$ "
             "и $\\rho_i$ (на схеме), и пусть свет испущен в точке $z_e$ вдоль трека. Тогда расстояние "
             "от точки испускания до модуля равно $d_i=\\rho_i/\\sin\\theta_c$, а вдоль трека от неё "
             "до пятки перпендикуляра — $z_i-z_e=d_i\\cos\\theta_c=d_i/n_g$. Складываем:")
    y = formula(fig, y, "$t_i \\;=\\; t_0 + \\dfrac{z_e}{c} + \\dfrac{d_i\\,n_g}{c}"
                        "\\;=\\; t_0 + \\dfrac{1}{c}\\left[\\, z_i + \\rho_i\\,"
                        "\\dfrac{n_g - 1/n_g}{\\sin\\theta_c} \\,\\right]$", size=15)
    y = body(fig, y,
             "Подставим $\\sin\\theta_c=\\sqrt{n_g^2-1}\\,/\\,n_g$ — дробь превращается "
             "в $\\sqrt{n_g^2-1}$, и остаётся классическая формула времени для трека:")
    y = formula(fig, y, "$t_i \\;=\\; t_0 \\;+\\; \\dfrac{1}{c}\\left[\\, z_i \\;+\\; "
                        "\\sqrt{n_g^2-1}\\;\\rho_i \\,\\right]$", size=16, box=True)
    body(fig, y,
         "В ней три неизвестных про сам трек: момент $t_0$, положение $r_0$ и направление $n$. "
         "Нам нужно условие, в котором от трека останется только направление, — потому что направление "
         "сеть оценивать умеет, а положение нет. Этим и займёмся на следующей странице.", color=INK)
    pdf.savefig(fig); plt.close(fig)


# ──────────────── страница про фронт: конус назад, свет вперёд ────────────────
def wave_axes(fig, rect):
    """Построение Маха: круги от прежних точек испускания, их общая касательная — конус фронта."""
    ax = fig.add_axes(rect); ax.set_facecolor(SURFACE); ax.set_axis_off()
    ax.set_xlim(5.2, 13.2); ax.set_ylim(-2.7, 2.7); ax.set_aspect("equal")
    now, al = 10.0, np.degrees(np.arcsin(1 / NG))        # полуугол конуса от оси, 47°
    ax.plot([5.4, now], [0, 0], color=MUTED, lw=1.0, ls="--")
    ax.add_patch(FancyArrowPatch((now, 0), (now + 2.4, 0), arrowstyle="-|>", mutation_scale=16,
                                 color=MAIN, lw=2.2))
    ax.text(now + 2.5, 0, " $n$", color=MAIN, size=13, va="center", weight="bold")
    for xk in (6.7, 7.6, 8.5, 9.2):
        ax.add_patch(plt.Circle((xk, 0), (now - xk) / NG, fill=False, color=LIGHT, lw=1.2))
        ax.plot(xk, 0, "o", color=TERRA, ms=5)
    ax.text(7.9, -0.42, "точки испускания", color=TERRA, size=9.5, ha="center", va="top")
    d = np.array([-np.sin(np.radians(al)), np.cos(np.radians(al))])
    for sgn in (1, -1):
        ax.plot([now, now + 3.5 * d[0]], [0, sgn * 3.5 * d[1]], color=MAIN, lw=2.0)
    ax.plot(now, 0, "o", color=MAIN, ms=9)
    ax.text(now + 0.15, -0.3, "мюон сейчас", color=MAIN, size=10, ha="left", va="top")
    ax.add_patch(Arc((now, 0), 2.2, 2.2, angle=0, theta1=180 - al, theta2=180, color=MAIN, lw=1.3))
    ax.text(now - 1.55, 0.3, f"{al:.0f}°", color=MAIN, size=11)
    base = np.array([now, 0]) + d * 2.2                   # точка на поверхности фронта
    ph = np.array([np.cos(np.radians(TH_C)), np.sin(np.radians(TH_C))]) * 1.5
    ax.add_patch(FancyArrowPatch(base, base + ph, arrowstyle="-|>", mutation_scale=15, color=SAND, lw=2))
    ax.text(*(base + ph + np.array([0.08, 0.12])), "фотон", color="#9a7530", size=10)
    ax.plot([base[0], base[0] + 1.3], [base[1], base[1]], color=MUTED, lw=0.8, ls=":")
    ax.add_patch(Arc(base, 1.5, 1.5, angle=0, theta1=0, theta2=TH_C, color=SAND, lw=1.3))
    ax.text(base[0] + 0.85, base[1] + 0.12, f"$\\theta_c$={TH_C:.0f}°", color="#9a7530", size=10.5)
    ax.text(6.2, 2.25, "фронт волны", color=MAIN, size=10)
    return ax


def page_wave(pdf):
    fig = page(pdf, "Конус назад, свет вперёд — это одно и то же",
               "почему на схеме трека стрелка фотона уходит вперёд")
    y = body(fig, 0.875,
             "Мюон идёт быстрее света в воде, и картина ровно как у самолёта за звуковым барьером. "
             "Построение то же: мюон испускал свет в прежних точках, от каждой волна разошлась кругом, "
             "и чем раньше была точка, тем круг больше. Общая касательная ко всем кругам и есть фронт — "
             "конус с вершиной на самом мюоне, вытянутый НАЗАД."
             "\n\n"
             "Его полуугол от оси: за время, пока мюон прошёл путь $L$, свет ушёл на $L/n_g$, значит "
             f"$\\sin\\alpha = 1/n_g$ и $\\alpha\\approx{np.degrees(np.arcsin(1 / NG)):.0f}°$.")
    wave_axes(fig, [0.06, y - 0.30, 0.88, 0.29])
    y = body(fig, y - 0.335,
             "А теперь куда летит сам фотон. Он всегда перпендикулярен фронту — это свойство любой волны. "
             f"Перпендикуляр к поверхности, наклонённой на {np.degrees(np.arcsin(1 / NG)):.0f}° назад, "
             f"смотрит ВПЕРЁД под углом $\\theta_c = 90° - \\alpha \\approx {TH_C:.0f}°$ к треку — "
             "жёлтая стрелка. Та же формула: $\\cos\\theta_c = 1/n_g$.")
    y = formula(fig, y, f"$\\sin\\alpha = 1/n_g \\;\\Longleftrightarrow\\; "
                        f"\\cos\\theta_c = 1/n_g, \\qquad \\alpha + \\theta_c = 90°$", size=14)
    body(fig, y,
         "Поэтому обе картинки верны и описывают одно: поверхность фронта тянется назад, а свет по ней "
         "бежит вперёд под 43°. На схеме трека (страница 1) нарисована именно траектория фотона, от точки "
         "испускания к модулю, и модуль поэтому стоит ниже по течению, чем точка испускания. В формуле "
         "времени это видно прямо: $z_i - z_e = d_i/n_g > 0$ — свет пришёл в модуль, который мюон миновал "
         "уже после испускания.", color=INK)
    pdf.savefig(fig); plt.close(fig)


# ───────────────────────────── страница 2: пара хитов ─────────────────────────────
def plane_axes(fig, rect):
    """Вид события с торца: трек — точка, два хита — две точки на известном расстоянии."""
    ax = fig.add_axes(rect); ax.set_facecolor(SURFACE); ax.set_axis_off()
    ax.set_xlim(-1.6, 12.6); ax.set_ylim(-1.6, 4.4); ax.set_aspect("equal")
    panels = ((np.array([1.5, 3.4]), np.array([3.9, 2.5]), np.array([0.9, 0.5]),
               "а) трек проходит в стороне", 2.7, np.array([-0.45, 0.0]), "right"),
              (np.array([8.2, 3.4]), np.array([10.6, 2.5]), None,
               "б) крайний случай: на одной прямой", 9.4, np.array([0.0, -0.4]), "center"))
    for a, b, p, lab, xc, loff, lha in panels:
        if p is None:                                  # продолжение отрезка за хит j
            d = (b - a) / np.linalg.norm(b - a)
            p = b + d * 2.0
        ax.plot([a[0], b[0]], [a[1], b[1]], color=MUTED, lw=1.3)
        ax.text(*((a + b) / 2 + np.array([0.15, 0.25])), "$|\\Delta r_\\perp|$", color=MUTED, size=11,
                ha="center")
        for q, c, nm, dy in ((a, WATER, "хит $i$", 0.42), (b, LIGHT, "хит $j$", 0.42)):
            ax.plot(*q, "s", color=c, ms=9)
            ax.text(q[0], q[1] + dy, nm, color=c, size=10, ha="center")
        for q, c, nm in ((a, WATER, "$\\rho_i$"), (b, LIGHT, "$\\rho_j$")):
            ax.plot([p[0], q[0]], [p[1], q[1]], ls="--", color=c, lw=1.5)
            m = (p + q) / 2
            d = (q - p) / np.linalg.norm(q - p)
            ax.text(*(m + np.array([-d[1], d[0]]) * 0.42), nm, color=c, size=11, ha="center", va="center")
        ax.plot(*p, "o", color=TERRA, ms=8)
        ax.text(*(p + loff), "трек\n(вид с торца)", color=TERRA, size=9.5, ha=lha,
                va="top" if loff[1] < 0 else "center")
        ax.text(xc, -1.3, lab, color=INK2, size=9.5, ha="center")
    return ax


def page2(pdf):
    fig = page(pdf, "Переход к паре хитов",
               "вычитаем формулы двух хитов и избавляемся от положения трека")
    y = body(fig, 0.875,
             "Напишем формулу для двух хитов и вычтем одну из другой. Момент $t_0$ сокращается сам, "
             "проекция на трек известна, если известно направление: $\\Delta z=n\\cdot\\Delta r$. "
             "Остаётся:")
    y = formula(fig, y, "$c\\,\\Delta t \\;=\\; n\\cdot\\Delta r \\;+\\; "
                        "\\sqrt{n_g^2-1}\\;(\\rho_j-\\rho_i)$", size=15)
    y = body(fig, y,
             "Вся неизвестность — в разности расстояний до трека. Посмотрим на событие с торца, "
             "в плоскости, перпендикулярной направлению: трек превращается в точку, два хита — в две "
             "точки на известном расстоянии $|\\Delta r_\\perp|$ друг от друга, а $\\rho_i$ "
             "и $\\rho_j$ — это расстояния от них до трека.")
    plane_axes(fig, [0.07, y - 0.205, 0.86, 0.195])
    y = body(fig, y - 0.225,
             "Трек может стоять где угодно, но разность расстояний от одной точки до двух фиксированных "
             "ограничена их взаимным расстоянием — неравенство треугольника:")
    y = formula(fig, y, "$|\\rho_j-\\rho_i| \\;\\leq\\; |\\Delta r_\\perp|$", size=15)
    y = body(fig, y,
             "Причём это не грубая оценка: в случае (б), когда трек лежит на продолжении отрезка между "
             "хитами, разность равна $|\\Delta r_\\perp|$ ровно. То есть разность пробегает весь "
             "отрезок от $-|\\Delta r_\\perp|$ до $+|\\Delta r_\\perp|$, и никакие значения внутри "
             "не запрещены. Подставляя её в формулу выше, получаем условие, в котором от трека осталось "
             "только направление:")
    y = formula(fig, y, "$\\left|\\; c\\,\\Delta t \\;-\\; n\\cdot\\Delta r \\;\\right| "
                        "\\;\\leq\\; \\sqrt{n_g^2-1}\\;\\left|\\Delta r_\\perp\\right|$",
                size=16, box=True)
    body(fig, y,
         "Это точное условие, а не оценка: пара хитов его выполняет тогда и только тогда, когда "
         "существует трек с направлением $n$, объясняющий оба хита сразу. Справа добавляется ещё "
         "$c\\,\\sigma_t$ — допуск на разброс времён, у нас 5 нс.", color=INK)
    pdf.savefig(fig); plt.close(fig)


# ───────────────────── страница 3: вложенность в световой конус ─────────────────────
def band_axes(fig, rect):
    """Разрешённое c·Δt/|Δr| в зависимости от угла между смещением пары и направлением трека."""
    ax = fig.add_axes(rect); ax.set_facecolor(SURFACE)
    psi = np.linspace(0, 180, 721)
    c, s_ = np.cos(np.radians(psi)), np.abs(np.sin(np.radians(psi)))
    ax.fill_between(psi, -NG, NG, color=ICE, alpha=0.8, lw=0, label="световой конус: «один свет вообще»")
    ax.fill_between(psi, c - K * s_, c + K * s_, color=WATER, alpha=0.85, lw=0,
                    label="трек с направлением $n$: «один трек»")
    ax.plot(psi, c, color=MAIN, lw=1.5, ls="--", label="$c\\,\\Delta t = n\\cdot\\Delta r$ — центр полосы")
    for sgn, xx in ((1, TH_C), (-1, 180 - TH_C)):
        ax.plot([xx, xx], [0, sgn * NG], color=TERRA, lw=1.1, ls=":")
        ax.plot([xx], [sgn * NG], "o", color=TERRA, ms=7, zorder=5)
    ax.annotate(f"касание при $\\psi=\\theta_c\\approx{TH_C:.0f}°$", xy=(TH_C, NG), xytext=(TH_C + 8, 1.52),
                color=TERRA, size=10, arrowprops=dict(arrowstyle="-", color=TERRA, lw=0.8))
    ax.set_xlim(0, 180); ax.set_ylim(-1.75, 1.78)
    ax.set_xticks([0, TH_C, 90, 180 - TH_C, 180])
    ax.set_xticklabels(["0°", f"{TH_C:.0f}°", "90°", f"{180 - TH_C:.0f}°", "180°"])
    ax.set_xlabel("угол $\\psi$ между смещением пары $\\Delta r$ и направлением $n$", color=INK2, size=10)
    ax.set_ylabel("разрешённое $c\\,\\Delta t\\,/\\,|\\Delta r|$", color=INK2, size=10)
    ax.grid(axis="y", color=GRID, lw=0.7); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9.5)
    ax.legend(frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(0.5, -0.32),
              labelcolor=INK2, handlelength=1.6)
    return ax


def page3(pdf):
    fig = page(pdf, "Это и есть «один свет», только с направлением",
               "условие трека строго вложено в световой конус")
    y = body(fig, 0.875,
             "«Два хита могли быть результатом одного света» без всякого знания направления означает, "
             "что свет успевает дойти от одного модуля до другого: "
             "$|\\Delta t|\\leq|\\Delta r|/c_{вод}$. Это световой конус. Покажем, что условие трека — "
             "это он же, суженный знанием направления."
             "\n\n"
             "Обозначим $a=n\\cdot\\Delta r$ (вдоль направления) и $b=|\\Delta r_\\perp|$ (поперёк), "
             "так что $a^2+b^2=|\\Delta r|^2$. Из условия трека сразу:")
    y = formula(fig, y, "$c\\,|\\Delta t| \\;\\leq\\; |a| + \\sqrt{n_g^2-1}\\;b \\;\\leq\\; "
                        "\\sqrt{1+(n_g^2-1)}\\;\\sqrt{a^2+b^2} \\;=\\; n_g\\,|\\Delta r|$", size=14)
    y = body(fig, y,
             "Второй переход — неравенство Коши–Буняковского. Делим на $c$ и получаем ровно световой "
             "конус. Равенство в нём достигается, когда $(|a|,b)$ и $(1,\\sqrt{n_g^2-1})$ параллельны, "
             f"то есть при $\\tan\\psi=\\sqrt{{n_g^2-1}}$ — а это и есть "
             f"$\\psi=\\theta_c\\approx{TH_C:.0f}°$: пара хитов лежит на одном черенковском фронте.")
    band_axes(fig, [0.14, y - 0.275, 0.76, 0.245])
    body(fig, y - 0.425,
         "Светлая полоса — световой конус, он одинаков для всех направлений. Синяя — условие трека: "
         "лежит внутри и касается границы ровно в двух точках, под черенковским углом вперёд и назад. "
         "Знание направления ничего не добавляет к «одному свету» — оно отсекает лишнее: пары, которые "
         "светом связать можно, но одним треком с данным $n$ — нельзя.", color=INK)
    pdf.savefig(fig); plt.close(fig)


# ───────────────────────────── страница 4: числа ─────────────────────────────
def page4(pdf):
    fig = page(pdf, "Что это даёт на данных", "22.10.2026, val направления; допуск 5 нс")
    ax = fig.add_axes([0.10, 0.625, 0.36, 0.20]); ax.set_facecolor(SURFACE)
    x = np.arange(2)
    ax.bar(x - 0.19, [96, 31], 0.36, color=ICE, edgecolor="none", label="световой конус")
    ax.bar(x + 0.19, [100, 16], 0.36, color=WATER, edgecolor="none", label="трек с направлением")
    for xi, (v1, v2) in zip(x, ((96, 100), (31, 16))):
        ax.text(xi - 0.19, v1 + 3, f"{v1} %", ha="center", color=INK2, size=10)
        ax.text(xi + 0.19, v2 + 3, f"{v2} %", ha="center", color=MAIN, size=10, weight="bold")
    ax.set_xticks(x); ax.set_xticklabels(["сигнальные\nпары", "шумовые\nпары"], color=INK2)
    ax.set_ylim(0, 128); ax.set_yticks([0, 50, 100])
    ax.set_ylabel("доля пар, проходящих условие", color=INK2, size=9.5)
    ax.grid(axis="y", color=GRID, lw=0.7); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9.5)
    ax.legend(frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(0.5, 1.22),
              ncol=1, labelcolor=INK2, handlelength=1.4)

    ax2 = fig.add_axes([0.60, 0.625, 0.31, 0.20]); ax2.set_facecolor(SURFACE)
    ax2.bar([0, 1], [6.1, 1.8], 0.5, color=[LIGHT, TERRA], edgecolor="none")
    for xi, v in zip([0, 1], [6.1, 1.8]):
        ax2.text(xi, v + 0.25, f"{v}°", ha="center", color=INK, size=11, weight="bold")
    ax2.set_xticks([0, 1]); ax2.set_xticklabels(["скан по\nпричинности", "сеть\nнаправления"], color=INK2)
    ax2.set_ylim(0, 8.2); ax2.set_ylabel("медиана ошибки, треки в кате", color=INK2, size=9.5)
    ax2.grid(axis="y", color=GRID, lw=0.7); ax2.set_axisbelow(True)
    for sp in ("top", "right"):
        ax2.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax2.spines[sp].set_color(AXIS)
    ax2.tick_params(colors=INK2, labelsize=9.5)

    y = body(fig, 0.585,
         "Слева: сигнальные пары проходят условие все — это проверка кода и единиц, они обязаны "
         "проходить, раз рождены настоящим треком. Содержательное число — шумовые: 16 % против 31 % "
         "у конуса без направления. Знание направления выкидывает половину случайных связей, "
         "не теряя ни одной настоящей."
         "\n\n"
         "Справа: если взять хиты, отобранные сетью сигнал/шум, и просто перебрать направления, выбрав "
         "то, при котором причинных связей больше всего (с поправкой на геометрию), получается 6.1° "
         "на треках в кате — без всякого обучения направлению. Наша сеть даёт 1.8°.")
    fig.text(0.08, y - 0.01, "Что осталось нерешённым", size=13, color=INK, weight="bold", va="top")
    y = body(fig, y - 0.05,
         "1. Условие выведено для трека. У каскада свет идёт из точки, и для него верно другое — конус "
         "точечного источника $|c\\,\\Delta t|\\leq n_g|\\Delta r|$, где направления нет вовсе. "
         "Поэтому скан на каскадах даёт 14.5°, а не 6°; им нужна своя матрица смежности.",
             indent="    ")
    y = body(fig, y,
         "2. Есть более сильное прочтение «одного света»: не «один трек», а «один акт испускания» — оба "
         "хита на одном конусе с одной вершиной. Это строже (у трека хиты обычно от разных точек), тоже "
         "зависит от направления и может оказаться резче. Проверка на парах — час работы; жду твоего "
         "слова, какое прочтение брать основным.", indent="    ")
    body(fig, y,
         "3. Число Перрона на сырых хитах указывает мимо: мешает геометрия — ширина полосы сама "
         "зависит от направления (видно на картинке со страницы 4). Лечится нормировкой на "
         "перестановку времён внутри события.", indent="    ")
    fig.text(0.08, 0.042, "Baikal-GVD · 2026-10-22_causal_graph · постановка Ивана Вячеславовича 21.09 и 09.10",
             size=9, color=MUTED)
    pdf.savefig(fig); plt.close(fig)


with PdfPages(OUT) as pdf:
    page1(pdf); page_wave(pdf); page2(pdf); page3(pdf); page4(pdf)
    d = pdf.infodict()
    d["Title"] = "Условие причинности пары хитов — вывод"
    d["Author"] = "Baikal-GVD"
print(OUT)
