"""Все метрики прогона pl_tr_s0 (точка + направление, v2.3, четверной бюджет) на одном листе.

Четыре панели с общей осью эпох: угол, точка в метрах, разрез по типам событий, разрез по
проходам петли. Жирное — скользящая медиана по 25 эпохам, тонкое — как есть.

Правило раскладки (правка 13.11 по замечанию Льва «некрасиво накладывается одно на другое»):
прогон идёт, поэтому правая часть каждой панели пуста — туда и уходят легенды. Легенда
крепится не к углу осей, а к доле LEG_X по оси x, то есть заведомо правее последней эпохи:
тогда её ширина уже не может наехать на кривые, сколько бы ни было подписей. Подписи опорных
горизонталей прижаты к правому краю и разведены по вертикали с легендой вручную.

Данные берутся из каталога CURVES (по умолчанию /tmp/curves), файл pl_all.csv — 15 столбцов,
выжимка из журнала прогона; trc.csv — контроль без головы точки.
"""
import csv, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "/Users/levossadtchi/baikal/scripts")
import baikal_style as bs
P = bs.PALETTE
CUR = os.environ.get("CURVES", "/tmp/curves")
BUDGET = 3272
LEG_X = 0.615          # левый край легенды в долях оси — правее последней пройденной эпохи

d = np.array([[float(x) for x in r] for r in csv.reader(open(f"{CUR}/pl_all.csv")) if len(r) == 15])
ep   = d[:, 0]
T_Med, V_Med, V68, V95 = d[:, 1], d[:, 2], d[:, 3], d[:, 4]
nuatm, nue2, vzv       = d[:, 5], d[:, 6], d[:, 7]
p1, p2, p3             = d[:, 8], d[:, 9], d[:, 10]
conf50                 = d[:, 11]
miss50, miss90, ld50   = d[:, 12], d[:, 13], d[:, 14]
ct = np.array([[float(x) for x in r] for r in csv.reader(open(f"{CUR}/trc.csv"))])

def sm(x, k=25):
    return np.array([np.median(x[max(0, i - k + 1):i + 1]) for i in range(len(x))])

NOW = int(ep[-1])
def last(x): return sm(x)[-1]

fig, axes = plt.subplots(4, 1, figsize=(11.6, 14.2), sharex=True,
                         gridspec_kw={"hspace": 0.17})
for a in axes:
    bs.setup(a, fig)
A, B, C, D = axes

def band(ax, y, color, label, ls="-", lw=1.8):
    ax.plot(ep, y, color=color, lw=0.5, alpha=0.16)
    ax.plot(ep, sm(y), color=color, lw=lw, ls=ls, label=label)

def legend(ax, y_top=1.0):
    leg = ax.legend(frameon=False, fontsize=10, loc="upper left",
                    bbox_to_anchor=(LEG_X, y_top), borderaxespad=0, labelspacing=0.55)
    for t in leg.get_texts():
        t.set_color(bs.INK2)

# ---------- A: угол ----------
band(A, V95,    P[2], f"95-й перцентиль — {last(V95):.2f}°")
band(A, V68,    P[1], f"68-й перцентиль — {last(V68):.2f}°")
band(A, V_Med,  P[0], f"медиана — {last(V_Med):.3f}°  ← главное число", lw=2.3)
band(A, T_Med,  bs.MUTED, f"она же на обучении — {last(T_Med):.3f}°", ls=(0, (3, 2)), lw=1.4)
band(A, conf50, P[4], f"уверенная половина — {last(conf50):.3f}°")
A.plot(ct[:, 0], sm(ct[:, 1]), color=P[3], lw=1.6, ls=(0, (5, 3)),
       label="контроль без точки — итог 1.187°")
A.set_yscale("log"); A.set_ylim(0.9, 48)
A.set_yticks([1, 2, 3, 5, 10, 20, 40]); A.set_yticklabels(["1", "2", "3", "5", "10", "20", "40"])
A.set_ylabel("ошибка направления, °")
A.set_title("Прогон pl_tr_s0 — точка и направление вместе, признаки v2.3, четверной бюджет\n"
            f"пройдено {NOW} эпох из {BUDGET}; жирное — скользящая медиана по 25 эпохам, "
            "тонкое — как есть",
            fontsize=12.5, color=bs.INK, loc="left", pad=14)
legend(A)

# ---------- B: точка ----------
band(B, miss90, P[1], f"промах, 90-й перцентиль — {last(miss90):.2f} м")
band(B, miss50, P[0], f"промах, медиана — {last(miss50):.3f} м  ← честная метрика", lw=2.3)
band(B, ld50,   P[3], f"между прямыми, медиана — {last(ld50):.3f} м  ← чему учим", lw=2.3)
B.set_yscale("log"); B.set_ylim(0.3, 45)
B.set_yticks([0.5, 1, 2, 5, 10, 25]); B.set_yticklabels(["0.5", "1", "2", "5", "10", "25"])
B.set_ylabel("расстояние до трека, м")
legend(B, y_top=0.74)          # ниже опорной линии тривиального ответа
# Планка «лучшая наша сеть — 0.913 м» СНЯТА 13.11.2026 по решению Льва: ступень 10 лестницы
# признана плохим экспериментом (вес точки 3.7, подобранный замером тяги градиента, а не единица),
# её число не годится в опору ни на графике, ни в тексте; опыт будет повторён заново.
# Остаётся только тривиальный ответ — он ни от какого прогона не зависит.
for yv, txt, dy in [(19.275, "тривиальный ответ — сам якорь, 19.3 м", 1.09)]:
    B.axhline(yv, color=bs.MUTED, lw=0.9, ls=(0, (2, 3)))
    B.annotate(txt, (BUDGET - 20, yv * dy), ha="right", va="bottom",
               fontsize=9.5, color=bs.MUTED)

# ---------- C: по типам событий ----------
band(C, nue2,  P[4], f"nue2 — {last(nue2):.3f}°")
band(C, nuatm, P[1], f"атмосферные — {last(nuatm):.3f}°")
band(C, vzv,   P[0], f"взвешенная медиана — {last(vzv):.3f}°", lw=2.3)
C.set_yscale("log"); C.set_ylim(1.2, 9)
C.set_yticks([1.5, 2, 3, 5, 8]); C.set_yticklabels(["1.5", "2", "3", "5", "8"])
C.set_ylabel("медиана по типам, °")
legend(C)

# ---------- D: проходы петли ----------
band(D, p1, P[2], f"после 1-го прохода — {last(p1):.3f}°")
band(D, p2, P[1], f"после 2-го — {last(p2):.3f}°")
band(D, p3, P[0], f"после 3-го — {last(p3):.3f}°  ← им и отчитываемся", lw=2.3)
D.set_yscale("log"); D.set_ylim(1.5, 9)
D.set_yticks([2, 3, 4, 6, 8]); D.set_yticklabels(["2", "3", "4", "6", "8"])
D.set_ylabel("медиана по проходам петли, °")
legend(D)
D.set_xlabel("виртуальная эпоха из 3272 "
             "(200 батчей по 48 событий; 101.4 эпохи = один проход по обучающей выборке)")
D.set_xlim(0, BUDGET)

for a in axes:
    a.axvline(NOW, color=bs.MUTED, lw=0.9, ls=(0, (4, 3)))
    a.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
A.annotate(f"сейчас {NOW}", (NOW - 40, 40), ha="right", va="center",
           fontsize=9.5, color=bs.MUTED)

fig.savefig("/Users/levossadtchi/baikal/figures/pl_tr_s0_all_metrics.png", dpi=160,
            bbox_inches="tight", facecolor=bs.SURFACE)
print("эпоха", NOW,
      "| угол med/68/95", f"{last(V_Med):.3f}/{last(V68):.3f}/{last(V95):.2f}",
      "| промах50/90", f"{last(miss50):.3f}/{last(miss90):.2f}",
      "| между50", f"{last(ld50):.3f}",
      "| нарушений инварианта", int((ld50 > miss50).sum()))
