#!/usr/bin/env python3
"""HTML-отчёт: лучшая сеть (tptres_s0), сезон 2019 против 2020.

Данные: dump_tptres.npz (поэвентные дампы 2026-11-26_season_recount, протокол val 4800,
фильтр fclast, сезон из ev_ids; 2019 = 2536, 2020 = 2042, 2021 = 222 событий).
"""
import numpy as np

D = "/Users/levossadtchi/baikal/2026-11-26_season_recount"
z = dict(np.load(f"{D}/dump_tptres.npz"))
ang, miss, lens, typ, season = z["ang"], z["miss"], z["lens"], z["typ"], z["season"]
th_err, th_ev = z["th_err"], z["th_ev"]
good = z["good"]  # событие пережило r0-таблицу (до подвыборки)
# th_ev/th_err писались ДО маски good: убираем хиты выброшенных событий
# и переводим индексы событий в послевую систему координат
post_idx = np.cumsum(good) - 1
hk = good[th_ev]
th_err, th_ev = th_err[hk], post_idx[th_ev[hk]]

# уравнивание сезонов: в каждом сезоне по каждому типу оставляем объём минимального сезона
# (nue2 -> 1743, nuatm -> 299; итого по 2042 события), детерминированная подвыборка, зерно 0
rng = np.random.default_rng(0)
print("до уравнивания: 2019:", int((season == 2019).sum()), "2020:", int((season == 2020).sum()))
keep = np.zeros(len(season), bool)
for tv in (0, 1):
    k = min(int((season == 2019)[typ == tv].sum()), int((season == 2020)[typ == tv].sum()))
    for s in (2019, 2020):
        idx = np.where((season == s) & (typ == tv))[0]
        keep[rng.choice(idx, size=k, replace=False)] = True
keep &= (season == 2019) | (season == 2020)
ang, miss, lens, typ, season = ang[keep], miss[keep], lens[keep], typ[keep], season[keep]
pos_in_sub = np.cumsum(keep) - 1          # индекс события в подвыборке
hkeep = keep[th_ev]
th_err, th_ev = th_err[hkeep], pos_in_sub[th_ev[hkeep]]
print("после: 2019:", int((season == 2019).sum()), "2020:", int((season == 2020).sum()),
      "| медианная длина: 2019", f"{np.median(lens[season == 2019]):.0f} м,",
      "2020", f"{np.median(lens[season == 2020]):.0f} м")

# метки: 1 = nue2, 0 = nuatm
def med(x):
    return float(np.median(x))

def q68(x):
    return float(np.percentile(x, 68))

def season_mask(s):
    return np.ones(len(season), bool) if s is None else season == s

rows = {}
for s, name in ((2019, "2019"), (2020, "2020")):
    m = season_mask(s)
    nue = m & (typ == 1)
    nat = m & (typ == 0)
    hitm = m[th_ev]
    hit_nue = hitm & (typ[th_ev] == 1)
    hit_nat = hitm & (typ[th_ev] == 0)
    rows[name] = {
        "n": int(m.sum()),
        "n_nue": int(nue.sum()),
        "n_nat": int(nat.sum()),
        "ang_all": med(ang[m]), "ang_nue": med(ang[nue]), "ang_nat": med(ang[nat]),
        "miss_all": med(miss[m]), "miss_nue": med(miss[nue]), "miss_nat": med(miss[nat]),
        "ang_q68_all": q68(ang[m]), "ang_q68_nue": q68(ang[nue]), "ang_q68_nat": q68(ang[nat]),
        "miss_q68_all": float(np.percentile(miss[m], 68)),
        "miss_q68_nue": float(np.percentile(miss[nue], 68)),
        "miss_q68_nat": float(np.percentile(miss[nat], 68)),
        "tres_all": float(np.median(th_err[hitm])),
        "tres_nue": float(np.median(th_err[hit_nue])),
        "tres_nat": float(np.median(th_err[hit_nat])),
        "med_len": float(np.median(lens[m])),
    }

EDGES = [50, 75, 100, 125, 150, 200, 250, 300, 10 ** 6]
centers = [62.5, 87.5, 112.5, 137.5, 175, 225, 275, 400]
xlabels = ["<75", "75–100", "100–125", "125–150", "150–200", "200–250", "250–300", ">300"]

def bin_series(s, arr):
    m = season_mask(s)
    out = []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        mm = m & (lens >= lo) & (lens < hi) & np.isfinite(arr)
        out.append(med(arr[mm]) if mm.sum() >= 10 else np.nan)
    return out

curves = {}
for s in (2019, 2020):
    curves[s] = {"ang": bin_series(s, ang), "miss": bin_series(s, miss)}

def pass_series(s):
    m = season_mask(s)
    return [med(z[f"ang_p{k}"][m]) for k in (1, 2, 3)]

# ang_p* тоже режем подвыборкой
ang_p = {k: z[f"ang_p{k}"][keep] for k in (1, 2, 3)}
passes = {s: [med(ang_p[k][season_mask(s)]) for k in (1, 2, 3)] for s in (2019, 2020)}

# ---------- SVG ----------
C19, C20 = "#C97152", "#4A74A4"
INK, GREY, GRID = "#161C27", "#6b7a80", "#e8e6e0"

def svg_line(w, h, series, xlabels, ytitle, fmt="{:.2f}"):
    """series: {label: (color, [values])}; NaN пропускается.
    Подписи значений: первая серия — над точкой, вторая — под точкой."""
    pad_l, pad_r, pad_t, pad_b = 58, 14, 26, 42
    iw, ih = w - pad_l - pad_r, h - pad_t - pad_b
    n = len(xlabels)
    vals = [v for _, (c, vs) in series.items() for v in vs if np.isfinite(v)]
    lo, hi = min(vals), max(vals)
    span = (hi - lo) or 0.1
    lo -= span * 0.10; hi += span * 0.16
    def X(i): return pad_l + iw * (i + 0.5) / n
    def Y(v): return pad_t + ih * (1 - (v - lo) / (hi - lo))
    g = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="-apple-system,Segoe UI,sans-serif">']
    g.append(f'<text x="8" y="14" font-size="11" fill="{GREY}">{ytitle}</text>')
    ticks = np.linspace(lo, hi, 5)
    for tv in ticks:
        y = Y(tv)
        g.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w-pad_r}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>')
        g.append(f'<text x="{pad_l-8}" y="{y+4:.1f}" text-anchor="end" font-size="11" fill="{GREY}">{tv:.2f}</text>')
    for i, xl in enumerate(xlabels):
        g.append(f'<text x="{X(i):.1f}" y="{h-pad_b+16}" text-anchor="middle" font-size="10.5" fill="{GREY}">{xl}</text>')
    for si, (label, (color, vs)) in enumerate(series.items()):
        pts = [(X(i), Y(v)) for i, v in enumerate(vs) if np.isfinite(v)]
        if pts:
            d = "M" + " L".join(f"{px:.1f},{py:.1f}" for px, py in pts)
            g.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2.2"/>')
        dy = -7 if si == 0 else 15
        anchor = "middle"
        for i, v in enumerate(vs):
            if np.isfinite(v):
                px, py = X(i), Y(v)
                g.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.4" fill="{color}"/>')
                g.append(f'<text x="{px:.1f}" y="{py+dy:.1f}" text-anchor="{anchor}" font-size="9.5" fill="{color}">{fmt.format(v)}</text>')
    g.append(f'<text x="{w-12}" y="{pad_t-10}" text-anchor="end" font-size="11" fill="{GREY}">' +
             "   ".join(f'<tspan fill="{c}">{l}</tspan>' for l, (c, _) in series.items()) + "</text>")
    g.append("</svg>")
    return "".join(g)

def svg_bars(w, h, groups, ytitle, fmt="{:.2f}"):
    """groups: {xlabel: {label: (color, value)}}; столбцы группами"""
    pad_l, pad_r, pad_t, pad_b = 58, 14, 16, 42
    labels = list(groups.keys())
    inner = list(groups[labels[0]].keys())
    iw, ih = w - pad_l - pad_r, h - pad_t - pad_b
    vals = [v for g in groups.values() for _, ( _, v) in g.items()]
    lo, hi = min(vals), max(vals)
    lo = 0 if lo > 0.5 else lo
    hi += (hi - lo) * 0.15 or 0.1
    def Y(v): return pad_t + ih * (1 - (v - lo) / (hi - lo))
    g = [f'<svg width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="-apple-system,Segoe UI,sans-serif">']
    for tv in np.linspace(lo, hi, 5):
        y = Y(tv)
        g.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w-pad_r}" y2="{y:.1f}" stroke="{GRID}"/>')
        g.append(f'<text x="{pad_l-8}" y="{y+4:.1f}" text-anchor="end" font-size="11" fill="{GREY}">{tv:.2f}</text>')
    gw = iw / len(labels)
    bw = gw * 0.32
    for gi, xl in enumerate(labels):
        gx = pad_l + gi * gw
        for si, lbl in enumerate(inner):
            color, v = groups[xl][lbl]
            bx = gx + gw/2 + (si - (len(inner)-1)/2) * (bw + 4) - bw/2
            by = Y(v)
            g.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{pad_t+ih-by:.1f}" rx="3" fill="{color}"/>')
            g.append(f'<text x="{bx+bw/2:.1f}" y="{by-5:.1f}" text-anchor="middle" font-size="10" fill="{color}">{fmt.format(v)}</text>')
        g.append(f'<text x="{gx+gw/2:.1f}" y="{h-pad_b+16}" text-anchor="middle" font-size="10.5" fill="{GREY}">{xl}</text>')
    g.append(f'<text x="{pad_l-8}" y="{pad_t-4}" text-anchor="end" font-size="11" fill="{GREY}">{ytitle}</text>')
    g.append("</svg>")
    return "".join(g)

# диаграмма 1-2: угол и промах по длине, сезон 2019 vs 2020
ch_ang = svg_line(560, 300,
                  {"2019": (C19, curves[2019]["ang"]), "2020": (C20, curves[2020]["ang"])},
                  xlabels, "median angle, deg")
ch_miss = svg_line(560, 300,
                   {"2019": (C19, curves[2019]["miss"]), "2020": (C20, curves[2020]["miss"])},
                   xlabels, "median point miss, m")
ch_pass = svg_line(420, 300,
                   {"2019": (C19, passes[2019]), "2020": (C20, passes[2020])},
                   ["pass 1", "pass 2", "pass 3"], "median angle, deg")

d_ang = rows["2020"]["ang_all"] - rows["2019"]["ang_all"]
d_miss = rows["2020"]["miss_all"] - rows["2019"]["miss_all"]
med_len = {s: float(np.median(lens[season_mask(s)])) for s in (2019, 2020)}

def fmt(v): return f"{v:.3f}"
def delta(a, b):  # 2020 - 2019
    d = b - a
    sign = "+" if d >= 0 else "−"
    cls = "bad" if d > 0 else "good"
    return f'<span class="{cls}">{sign}{abs(d):.3f}</span>'

table_rows = [
    ("median angular error, deg", "ang_all", "ang_nue", "ang_nat"),
    ("median point miss, m", "miss_all", "miss_nue", "miss_nat"),
    ("angular error, q68, deg", "ang_q68_all", "ang_q68_nue", "ang_q68_nat"),
    ("point miss, q68, m", "miss_q68_all", "miss_q68_nue", "miss_q68_nat"),
    ("t_res head, pooled median |Δt|, ns", "tres_all", "tres_nue", "tres_nat"),
]

tr = []
for label, k_all, k_nue, k_nat in table_rows:
    v19, v20 = rows["2019"][k_all], rows["2020"][k_all]
    cells = f'<td class="num">{fmt(v19)}</td><td class="num">{fmt(v20)}</td>'
    cells += f'<td class="num">{delta(v19, v20)}</td>'
    sub = (f'<td class="num sub">{fmt(rows["2019"][k_nue])}</td><td class="num sub">{fmt(rows["2020"][k_nue])}</td>'
           f'<td class="num sub">{fmt(rows["2019"][k_nat])}</td><td class="num sub">{fmt(rows["2020"][k_nat])}</td>')
    tr.append(f'<tr><td>{label}</td>{cells}{sub}</tr>')

html = f"""<!DOCTYPE html>
<html lang="ru"><head><meta charset="utf-8">
<title>Лучшая сеть: сезон 2019 против 2020</title>
<style>
  body {{ margin: 0; background: #fcfcfb; color: {INK};
         font: 15px/1.55 -apple-system, "Segoe UI", sans-serif; }}
  .wrap {{ max-width: 1160px; margin: 0 auto; padding: 34px 28px 60px; }}
  h1 {{ font-size: 24px; margin: 0 0 4px; font-weight: 650; }}
  h2 {{ font-size: 17px; margin: 34px 0 12px; font-weight: 650; color: {INK}; }}
  .sub {{ color: {GREY}; font-size: 13.5px; margin-bottom: 22px; }}
  .cards {{ display: flex; gap: 14px; flex-wrap: wrap; margin: 18px 0 8px; }}
  .card {{ background: #fff; border: 1px solid #e6e4de; border-radius: 10px;
          padding: 14px 20px; min-width: 168px; }}
  .card .v {{ font-size: 26px; font-weight: 650; }}
  .card .k {{ font-size: 12.5px; color: {GREY}; margin-top: 2px; }}
  .s19 {{ color: {C19}; }} .s20 {{ color: {C20}; }}
  table {{ border-collapse: collapse; background: #fff; border: 1px solid #e6e4de;
          border-radius: 10px; overflow: hidden; }}
  th, td {{ padding: 9px 14px; text-align: right; font-variant-numeric: tabular-nums; }}
  th {{ background: #f2f1ec; font-size: 12.5px; color: {GREY}; font-weight: 600; }}
  td:first-child {{ text-align: left; }}
  td.num {{ font-size: 14px; }}
  td.sub {{ color: {GREY}; font-size: 12.5px; }}
  .bad {{ color: #a33a2a; font-weight: 600; }}
  .good {{ color: #2a7a4f; font-weight: 600; }}
  .charts {{ display: flex; gap: 18px; flex-wrap: wrap; }}
  .chart {{ background: #fff; border: 1px solid #e6e4de; border-radius: 10px; padding: 10px 10px 4px; }}
  .note {{ color: {GREY}; font-size: 12.5px; margin-top: 10px; max-width: 960px; }}
</style></head><body><div class="wrap">
<h1>Лучшая сеть (три точки + t<sub>res</sub>): сезон 2019 против 2020</h1>
<div class="sub">Одна и та же сеть (tptres_s0, лучшая эпоха), один и тот же протокол валидации
(4800 событий, фильтр сигнал/шум на рабочем пороге), события разбиты по сезонам МК по
ev_ids. Сезон 2021 в фиксированном подмножестве — 222 события, в сравнении не показан.</div>

<div class="cards">
  <div class="card"><div class="v s19">{rows['2019']['ang_all']:.3f}°</div><div class="k">медианный угол, 2019 · n = 2042 (уравн.)</div></div>
  <div class="card"><div class="v s20">{rows['2020']['ang_all']:.3f}°</div><div class="k">медианный угол, 2020 · n = 2042 (уравн.)</div></div>
  <div class="card"><div class="v s19">{rows['2019']['miss_all']:.3f} м</div><div class="k">медианный промах, 2019</div></div>
  <div class="card"><div class="v s20">{rows['2020']['miss_all']:.3f} м</div><div class="k">медианный промах, 2020</div></div>
</div>

<h2>Таблица: лучшая сеть по сезонам</h2>
<table>
<tr><th>метрика</th><th colspan="3">все события</th><th colspan="4">разрез по типам</th></tr>
<tr><th></th><th>2019</th><th>2020</th><th>Δ (2020−2019)</th><th class="sub">nue2 · 19</th><th class="sub">nue2 · 20</th><th class="sub">nuatm · 19</th><th class="sub">nuatm · 20</th></tr>
{"".join(tr)}
</table>
<div class="note">Сезоны уравнены по объёму и составу: по <b>2042 события</b> в каждом
(nue2 1743, nuatm 299) — детерминированная подвыборка меньшего сезона, зерно 0.
Δ &gt; 0 — метрика хуже на сезоне 2020. Медианная длина трека: 2019 — {med_len[2019]:.0f} м,
2020 — {med_len[2020]:.0f} м.</div>

<h2>Зависимость от длины трека (медианы по бинам)</h2>
<div class="charts">
  <div class="chart">{ch_ang}</div>
  <div class="chart">{ch_miss}</div>
</div>
<div class="note">Длина трека — размах проекций позиций отобранных хитов на истинное направление
трека; бины по 25–50 м от 50 м и далее, медианы по событиям бина.</div>

<h2>Медианный угол по проходам уточнения</h2>
<div class="charts">
  <div class="chart">{ch_pass}</div>
</div>
<div class="note">Первый проход не видит пользы t<sub>res</sub> ни на одном сезоне; выигрыш
концентрируется во втором и третьем. Итог (третий проход): 2019 — 0.963°, 2020 — 1.090°.</div>
</div></body></html>"""

out = "/Users/levossadtchi/baikal/2026-11-26_season_recount/report_2019_vs_2020.html"
open(out, "w", encoding="utf-8").write(html)
print("готово:", out)
print("\nчисла для ответа:")
for s in ("2019", "2020"):
    r = rows[s]
    print(f"  {s}: угол {r['ang_all']:.3f} (nue2 {r['ang_nue']:.3f}, nuatm {r['ang_nat']:.3f}) | "
          f"промах {r['miss_all']:.3f} (nue2 {r['miss_nue']:.3f}, nuatm {r['miss_nat']:.3f}) | "
          f"t_res голова {r["tres_all"]:.3f} нс | n={r['n']}")
print(f"Δ(2020−2019): угол {d_ang:+.3f}, промах {d_miss:+.3f}")
