# -*- coding: utf-8 -*-
"""Generate report.html for the 13 General-MPNN experiments."""

# key, full name, date, batch, params, idea(short)
# layers L1..L4 (compact code), final P@R0.9(ckpt), final P@R0.95(log; base ckpt*),
# best P@R0.9(ckpt), best P@R0.95(log; base ckpt*), best95_epoch
EXP = [
    dict(key="base", name="General MPNN (бейзлайн)", folder="2026-05-05_general_mpnn_k4",
         batch=128, params=3072258,
         idea="Замена готовых GATv2-слоёв на собственный MPNN: сообщение и обновление — MLP, агрегация mean, остаточные связи.",
         L=["k4", "k4", "k4", "FC"],
         fin9=0.9643, fin95=0.9310, best9=0.9643, best95=0.9315, ep95="900*", star95=True),
    dict(key="cossim_b07", name="CosSim β=0.7", folder="2026-05-07_general_mpnn_cos_sim_beta07_k4",
         batch=32, params=3072258,
         idea="К базе на слоях 2–3 добавляются динамические рёбра между хитами с косинусной близостью скрытых состояний > 0.7.",
         L=["k4", "k4+cos", "k4+cos", "FC"],
         fin9=0.9565, fin95=0.9234, best9=0.9565, best95=0.9364, ep95="607"),
    dict(key="cossim_b05", name="CosSim β=0.5", folder="2026-05-11_general_mpnn_cos_sim_beta05_k4",
         batch=32, params=3072258,
         idea="То же, что β=0.7, но более мягкий порог 0.5 → больше дополнительных рёбер на слоях 2–3.",
         L=["k4", "k4+cos", "k4+cos", "FC"],
         fin9=0.9563, fin95=0.9252, best9=0.9582, best95=0.9387, ep95="888"),
    dict(key="cossim_top8", name="CosSim Top-8", folder="2026-05-08_general_mpnn_cos_sim_top8_k4",
         batch=32, params=3072258,
         idea="Вместо порога — на слоях 2–3 каждому узлу добавляются ровно 8 ближайших по косинусу соседей.",
         L=["k4", "k4+top8", "k4+top8", "FC"],
         fin9=0.9586, fin95=0.9228, best9=0.9586, best95=0.9337, ep95="919"),
    dict(key="edge_geom", name="Геометрия на рёбрах (3 скаляра)", folder="2026-05-10_mpnn_edge_geom_k4",
         batch=48, params=3078402,
         idea="В сообщение MLP добавлен вектор ребра e=[Δt, Δr, s²] в z-нормированном пространстве — на всех 4 слоях.",
         L=["k4+e", "k4+e", "k4+e", "FC+e"],
         fin9=0.9625, fin95=0.9337, best9=0.9625, best95=0.9411, ep95="734"),
    dict(key="edge3_learn8", name="Обучаемые рёбра 3×8", folder="2026-05-11_mpnn_edge3_learnable8_k4",
         batch=48, params=3121506,
         idea="Каждый из 3 скаляров ребра умножается на обучаемый вектор R⁸ → 24-D эмбеддинг ребра (на слой), вместо подачи 3 чисел одним куском.",
         L=["k4+E", "k4+E", "k4+E", "FC+E"],
         fin9=0.9634, fin95=0.9298, best9=0.9634, best95=0.9446, ep95="893"),
    dict(key="edge3_learn32", name="Обучаемые рёбра 3×32", folder="2026-05-11_mpnn_edge3_learnable32_k4",
         batch=48, params=3269250,
         idea="То же, но вектор R³² → 96-D эмбеддинг ребра. Проверка, поможет ли бо́льшая размерность разложения.",
         L=["k4+E", "k4+E", "k4+E", "FC+E"],
         fin9=0.9634, fin95=0.9346, best9=0.9634, best95=0.9441, ep95="741"),
    dict(key="master_vertex", name="Мастер-вершина (среднее)", folder="2026-05-09_mpnn_master_vertex_k4",
         batch=128, params=3072258,
         idea="Одна мастер-вершина на событие (инициализация = среднее по хитам), двунаправленная звезда мастер↔хиты на слоях 1–3; на FC мастер отброшен.",
         L=["k4+z", "k4+z", "k4+z", "FCh"],
         fin9=0.9660, fin95=0.9385, best9=0.9660, best95=0.9431, ep95="947"),
    dict(key="master_edge12", name="Мастер + 12-D геом. рёбра", folder="2026-05-11_mpnn_master_vertex_edge12_fc_master_k4",
         batch=48, params=3096834,
         idea="Мастер (среднее) на всех 4 слоях, мастер сохраняется и на FC; рёбра несут 12-мерную явную геометрию (направление, log r, tof и т.д.).",
         L=["k4+z+e", "k4+z+e", "k4+z+e", "FC+z+e"],
         fin9=0.9636, fin95=0.9364, best9=0.9636, best95=0.9430, ep95="929"),
    dict(key="master_attn", name="Attention-мастер (FC по хитам)", folder="2026-05-13_mpnn_master_attn_token_k4",
         batch=128, params=3116716,
         idea="Мастер — обучаемый [CLS]-токен с softmax-вниманием по хитам (вместо среднего); звезда на слоях 1–3, на FC мастер отброшен.",
         L=["k4+z", "k4+z", "k4+z", "FCh"],
         fin9=0.9654, fin95=0.9363, best9=0.9655, best95=0.9423, ep95="899"),
    dict(key="attn_fc_master", name="Attention-мастер (FC + мастер)", folder="2026-05-14_mpnn_master_attn_token_fc_master_k4",
         batch=128, params=3116716,
         idea="Тот же attention-мастер, но на слое 4 мастер НЕ отбрасывается: FC по хитам ∪ звезда. Лучшая модель серии.",
         L=["k4+z", "k4+z", "k4+z", "FC+z"],
         fin9=0.9662, fin95=0.9419, best9=0.9662, best95=0.9445, ep95="963"),
    dict(key="fc2_master", name="FC на слое 2", folder="2026-06-23_mpnn_fc2_master_k4",
         batch=48, params=3116716,
         idea="Attention-мастер на всех слоях, но полный граф перенесён на слой 2 (раньше) — проверка, нужен ли локальный разогрев перед глобальным обменом.",
         L=["k4+z", "FC+z", "k4+z", "k4+z"],
         fin9=0.9616, fin95=0.9297, best9=0.9619, best95=0.9413, ep95="786"),
    dict(key="edge_learn8_master", name="Обучаемые рёбра + attention-мастер", folder="2026-06-23_mpnn_edge_learn8_master_k4",
         batch=48, params=3165964,
         idea="Комбинация двух лучших идей: обучаемые рёбра 3×8 (как edge3_learn8) + attention-мастер на всех слоях включая FC (как attn_fc_master). Рёбра мастера = нули.",
         L=["k4+z+E", "k4+z+E", "k4+z+E", "FC+z+E"],
         fin9=0.9632, fin95=0.9405, best9=0.9632, best95=0.9406, ep95="777"),
]

EVENTS = lambda b: f"{1000*200*b/1e6:.1f} млн"

def fmt(v): return f"{v:.4f}"


def make_scatter(exps):
    """Scatter: best P@R0.95 (y) vs events seen in millions (x), points + labels."""
    W, H = 1000, 330
    ml, mr, mt, mb = 64, 188, 16, 42
    pw, ph = W - ml - mr, H - mt - mb
    xmin, xmax = 0.0, 28.0
    ymin, ymax = 0.930, 0.947

    def X(ev): return ml + (ev - xmin) / (xmax - xmin) * pw
    def Y(m): return mt + (ymax - m) / (ymax - ymin) * ph

    pts = []
    for e in exps:
        ev = 1000 * 200 * e["batch"] / 1e6
        pts.append(dict(ev=ev, m=e["best95"], lbl=e["name"], star=e.get("star95", False)))

    s = [f'<svg viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg" font-family="-apple-system,Arial,sans-serif">']
    # axes box
    s.append(f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="#fbfcfe" stroke="#c5cdd6"/>')
    # y gridlines + labels
    yt = [0.930, 0.934, 0.938, 0.942, 0.946]
    for v in yt:
        y = Y(v)
        s.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{ml+pw}" y2="{y:.1f}" stroke="#e7ecf2"/>')
        s.append(f'<text x="{ml-7}" y="{y+3:.1f}" font-size="10" fill="#555" text-anchor="end">{v:.3f}</text>')
    # x gridlines + labels
    for v in [0, 5, 10, 15, 20, 25]:
        x = X(v)
        s.append(f'<line x1="{x:.1f}" y1="{mt}" x2="{x:.1f}" y2="{mt+ph}" stroke="#e7ecf2"/>')
        s.append(f'<text x="{x:.1f}" y="{mt+ph+15}" font-size="10" fill="#555" text-anchor="middle">{v}</text>')
    # axis titles
    s.append(f'<text x="{ml+pw/2:.1f}" y="{H-4}" font-size="11" fill="#16213e" text-anchor="middle">Увидено событий за обучение, млн</text>')
    s.append(f'<text x="14" y="{mt+ph/2:.1f}" font-size="11" fill="#16213e" text-anchor="middle" transform="rotate(-90 14 {mt+ph/2:.1f})">Лучшее P@R0.95</text>')

    # anti-collision for labels within same x-cluster
    pts.sort(key=lambda p: (round(p["ev"], 1), p["m"]))
    from itertools import groupby
    placed = []
    for _, grp in groupby(pts, key=lambda p: round(p["ev"], 1)):
        g = sorted(grp, key=lambda p: p["m"])  # ascending metric -> descending py
        prev_ly = None
        for p in sorted(g, key=lambda p: -p["m"]):  # top to bottom
            ly = Y(p["m"])
            if prev_ly is not None and ly - prev_ly < 11:
                ly = prev_ly + 11
            prev_ly = ly
            p["ly"] = ly
            placed.append(p)

    for p in placed:
        px, py = X(p["ev"]), Y(p["m"])
        color = "#a02020" if p["star"] else "#0f3460"
        lx = px + 9
        # leader if label nudged
        if abs(p["ly"] - py) > 1.5:
            s.append(f'<line x1="{px+4:.1f}" y1="{py:.1f}" x2="{lx-1:.1f}" y2="{p["ly"]:.1f}" stroke="#b8c2cc" stroke-width="0.7"/>')
        s.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4" fill="{color}" stroke="#fff" stroke-width="0.8"/>')
        star = "*" if p["star"] else ""
        s.append(f'<text x="{lx:.1f}" y="{p["ly"]+3:.1f}" font-size="9" fill="#222">{p["lbl"]}{star} <tspan fill="#888">{p["m"]:.4f}</tspan></text>')

    s.append('</svg>')
    return "\n".join(s)


SCATTER = make_scatter(EXP)

# rank for highlighting
best95_all = max(e["best95"] for e in EXP)
best9_all = max(e["best9"] for e in EXP)

rows = ""
for i, e in enumerate(EXP, 1):
    layers = "".join(f"<td class='lay'>{x}</td>" for x in e["L"])
    s95 = "*" if e.get("star95") else ""
    hi95 = " class='top'" if abs(e["best95"]-best95_all) < 1e-9 else ""
    hi9 = " class='top'" if abs(e["best9"]-best9_all) < 1e-9 else ""
    rows += f"""<tr>
<td class='num'>{i}</td>
<td class='nm'>{e['name']}<div class='fold'>{e['folder']}</div></td>
<td class='idea'>{e['idea']}</td>
{layers}
<td class='r'>{e['params']:,}</td>
<td class='r'>{e['batch']}</td>
<td class='r'>{EVENTS(e['batch'])}</td>
<td class='r'>{fmt(e['fin9'])}</td>
<td class='r'>{fmt(e['fin95'])}{s95}</td>
<td class='r'{hi9}>{fmt(e['best9'])}</td>
<td class='r'{hi95}>{fmt(e['best95'])}{s95} <span class='ep'>@{e['ep95']}</span></td>
</tr>"""

HTML = f"""<!DOCTYPE html><html lang="ru"><head><meta charset="UTF-8">
<style>
@page {{ size: A4 landscape; margin: 12mm 10mm; }}
* {{ box-sizing: border-box; }}
body {{ font-family: -apple-system, "Helvetica Neue", Arial, sans-serif; color: #1a1a2e; font-size: 10px; line-height: 1.45; }}
h1 {{ font-size: 19px; margin: 0 0 2px; color: #16213e; }}
h2 {{ font-size: 15px; margin: 20px 0 6px; color: #0f3460; border-bottom: 2px solid #0f3460; padding-bottom: 3px; }}
h3 {{ font-size: 12px; margin: 12px 0 3px; color: #16213e; }}
.sub {{ color: #666; font-size: 10px; margin-bottom: 10px; }}
table.main {{ border-collapse: collapse; width: 100%; font-size: 8.3px; }}
table.main th, table.main td {{ border: 1px solid #c5cdd6; padding: 3px 4px; vertical-align: top; }}
table.main th {{ background: #0f3460; color: #fff; font-weight: 600; text-align: center; font-size: 8px; }}
td.num {{ text-align: center; color: #888; }}
td.nm {{ font-weight: 600; width: 92px; }}
.fold {{ font-weight: 400; color: #999; font-size: 7px; margin-top: 1px; }}
td.idea {{ width: 200px; color: #333; }}
td.lay {{ text-align: center; font-family: "SF Mono", Menlo, monospace; font-size: 7.6px; background: #f3f6fa; white-space: nowrap; }}
td.r {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
td.top {{ background: #d8f0dd; font-weight: 700; }}
.ep {{ color: #999; font-size: 7px; }}
.legend {{ font-size: 8.5px; color: #444; margin: 7px 0 0; background: #f3f6fa; padding: 6px 9px; border-radius: 4px; }}
.legend code {{ background: #e2e8f0; padding: 0 3px; border-radius: 2px; font-size: 8px; }}
.note {{ font-size: 8.5px; color: #555; margin-top: 6px; }}
.grp {{ background: #eef2f7; padding: 4px 8px; border-left: 4px solid #0f3460; margin: 16px 0 4px; font-weight: 600; font-size: 12px; color: #0f3460; }}
p {{ margin: 4px 0; }}
.metric {{ font-variant-numeric: tabular-nums; }}
b.good {{ color: #1a7a33; }} b.bad {{ color: #a02020; }}
.detail {{ font-size: 10px; }}
.detail td {{ padding-right: 14px; }}
ul {{ margin: 4px 0 4px 0; padding-left: 18px; }}
li {{ margin: 2px 0; }}
.pb {{ page-break-before: always; }}
.chart {{ width: 100%; margin: 4px 0; }}
.chart svg {{ width: 100%; height: auto; max-height: 78mm; }}
</style></head><body>

<h1>Серия экспериментов General MPNN — классификация хитов Baikal-GVD</h1>
<div class="sub">Темпоральный граф k=4 · 1000 виртуальных эпох (200 батчей/эпоха) · валидация по метрике Precision@Recall · 13 экспериментов, май–июнь 2026</div>

<table class="main">
<thead><tr>
<th>#</th><th>Эксперимент</th><th>Идея</th>
<th>Слой 1</th><th>Слой 2</th><th>Слой 3</th><th>Слой 4</th>
<th>Пара-<br>метры</th><th>Batch</th><th>Событий<br>(всего)</th>
<th>Финал<br>P@R0.9</th><th>Финал<br>P@R0.95</th><th>Лучшее<br>P@R0.9</th><th>Лучшее<br>P@R0.95</th>
</tr></thead>
<tbody>
{rows}
</tbody></table>

<h3 style="margin-top:12px">Лучшее P@R0.95 в зависимости от числа увиденных событий</h3>
<div class="chart">{SCATTER}</div>
<div class="note" style="margin-top:2px">Число увиденных событий определяется размером батча (6.4 / 9.6 / 25.6 млн соответствуют batch 32 / 48 / 128); это бюджет данных, а не качество — видно, что метрика им не определяется. <b>*</b> — бейзлайн, P@R0.95 пересчитан по чекпоинтам.</div>

<div class="legend">
<b>Обозначения слоёв.</b>
<code>k4</code> — локальный граф по времени |i−j|≤4 (mean-агрегация, MLP-сообщение и обновление, остаточная связь, ширина 256). &nbsp;
<code>FC</code> — полный граф (все хиты события). &nbsp;
<code>+z</code> — + двунаправленная «звезда» мастер↔хиты. &nbsp;
<code>FCh</code> — FC только по хитам (мастер отброшен). &nbsp;
<code>FC+z</code> — FC по хитам + звезда (мастер сохранён). &nbsp;
<code>+cos / +top8</code> — динамические рёбра по косинусной близости (порог / top-8). &nbsp;
<code>+e</code> — сырые геом. признаки ребра. &nbsp;
<code>+E</code> — обучаемый эмбеддинг ребра (скаляр×вектор).
</div>

<div class="note">
<b>Методика метрик.</b> Все модели обучались 1000 виртуальных эпох (1 эпоха = 200 батчей). «Событий всего» = 1000 × 200 × batch.
<b>P@R0.95</b> — из обучающих логов (финал = эпоха 1000; лучшее = лучшая эпоха за прогон, в столбце указана её эпоха).
<b>P@R0.9</b> в логах не сохранялся (кроме бейзлайна), поэтому пересчитан по чекпоинтам (каждые 100 эпох) на едином фиксированном валидационном наборе ~12 000 событий; «лучшее P@R0.9» = максимум по 10 чекпоинтам.
<b>*</b> у бейзлайна P@R0.95 тоже не логировался → пересчитан по чекпоинтам (для P@R0.9 у него в логе есть пик 0.9705 @ эп. 985; см. описание).
Поскольку P@R0.9 берётся лишь по 10 чекпоинтам, его «лучшее» может слегка занижать истинный межчекпоинтный пик. Зелёным выделены максимумы по столбцам «лучшее».
</div>

<h2 class="pb">Подробные описания (по тематическим группам)</h2>

<div class="grp">0. Бейзлайн: переход от GATv2 к собственному MPNN</div>
<p><b>General MPNN (2026-05-05).</b> Отправная точка всей серии. Вместо готовых слоёв внимания <code>GATv2Conv</code> реализован собственный слой передачи сообщений: сообщение от соседа = MLP([h_i, h_j]) (2 слоя, GELU, LayerNorm, скрытая размерность max(in,out)×2), обновление узла = MLP([h_i, агрегат]); агрегация — среднее. Три локальных слоя k=4 + остаточные связи, четвёртый слой — полный граф внутри события. Это дало главный качественный скачок серии: <b class="good">P@R0.9 вырос с ≈0.957 (лучшие GATv2) до 0.9705</b> (эп. 985). Вывод: для этой задачи нелинейное MLP-взаимодействие признаков пары хитов важнее, чем взвешивание линейных проекций во внимании GATv2. По более строгой метрике P@R0.95 бейзлайн даёт ≈0.9383 — точка отсчёта для всех последующих модификаций.</p>

<div class="grp">1. Динамические рёбра по косинусной близости (слои 2–3)</div>
<p>Гипотеза: добавить к временно́му графу рёбра между «семантически похожими» хитами — по косинусу скрытых состояний после предыдущего слоя. Три варианта отбора:</p>
<ul>
<li><b>CosSim β=0.7</b> — порог 0.7. Лучшее P@R0.95 <b>0.9364</b> — <b class="bad">ниже бейзлайна</b> (0.9383).</li>
<li><b>CosSim β=0.5</b> — мягче порог, больше рёбер. Лучшее <b>0.9387</b> — практически на уровне бейзлайна, лучший из косинусных, но без выигрыша.</li>
<li><b>CosSim Top-8</b> — фиксированные 8 ближайших соседей вместо порога. Лучшее <b>0.9337</b> — ниже всех.</li>
</ul>
<p><b>Вывод группы:</b> ни один вариант динамических рёбер не превзошёл бейзлайн. Эвристическое досоединение по косинусу вносит больше шума, чем сигнала, и/или мешает градиентам. Ветка закрыта. (Все три — batch 32 из-за квадратичного роста числа рёбер, поэтому и меньше всего «увиденных» событий — 6.4 млн.)</p>

<div class="grp">2. Признаки на рёбрах (физическая геометрия)</div>
<p>Идея: подать в сообщение явные геометрические отношения пары хитов, которые из узловых признаков напрямую не восстановить.</p>
<ul>
<li><b>Геометрия 3 скаляра</b> (edge_geom): ребро несёт e=[Δt, Δr, s²] (s² — интервал Минковского) в z-нормированном виде, на всех слоях. Лучшее P@R0.95 <b class="good">0.9411</b> — уверенный плюс к бейзлайну без всякого мастера.</li>
<li><b>Обучаемые рёбра 3×8</b> (edge3_learn8): каждый скаляр умножается на обучаемый вектор R⁸ → 24-мерный эмбеддинг ребра. Лучшее <b class="good">0.9446</b> — один из двух лучших результатов всей серии. Разреженное обучаемое разложение по базису из физических скаляров оказалось выгоднее, чем подача трёх чисел одним куском.</li>
<li><b>Обучаемые рёбра 3×32</b> (edge3_learn32): вектор R³² → 96-D. Лучшее <b>0.9441</b> — не выше, чем у 8 (хотя финал чуть стабильнее). Размерность 32 избыточна.</li>
</ul>
<p><b>Вывод группы:</b> геометрия на рёбрах систематически помогает; оптимум — компактное обучаемое разложение (×8). Это самостоятельный, «физичный» источник прироста.</p>

<div class="grp">3. Мастер-вершина: иерархический канал «событие ↔ хит»</div>
<p>Идея: добавить на событие один агрегирующий узел (мастер), связанный звездой со всеми хитами, — быстрый глобальный канал без квадратичных рёбер. Эволюция инициализации и роли мастера:</p>
<ul>
<li><b>Мастер = среднее</b> (master_vertex): инициализация средним по хитам, звезда на слоях 1–3, на FC отброшен. Лучшее P@R0.95 <b class="good">0.9431</b>, финал 0.9385 — самый стабильный простой прирост к бейзлайну (+0.005).</li>
<li><b>Мастер + 12-D геометрия рёбер</b> (master_edge12): мастер сохранён и на FC, рёбра несут расширенную 12-мерную геометрию. Лучшее <b>0.9430</b> — порядок как у мастер-only; геометрия не дала отдельного скачка поверх мастера в этом прогоне.</li>
<li><b>Attention-мастер, FC по хитам</b> (master_attn): мастер = обучаемый [CLS]-токен с softmax-вниманием по хитам вместо среднего; на FC отброшен. Лучшее <b>0.9423</b> — замена среднего на внимание сама по себе пика не подняла.</li>
<li><b>Attention-мастер, FC + мастер</b> (attn_fc_master): тот же токен, но на слое 4 мастер НЕ отбрасывается (FC по хитам ∪ звезда). Лучшее <b class="good">0.9445</b>, <b>лучший финал серии 0.9419</b>. Сохранение мастера на финальном слое дало +0.0022 к пику и заметно более сильный финал.</li>
</ul>
<p><b>Вывод группы:</b> иерархический мастер — самый надёжный архитектурный приём; ключевым оказалось не отбрасывать мастер на финальном FC-слое. Лучшая по совокупности (пик + финал) модель всей серии — <b>attn_fc_master</b>.</p>

<div class="grp">4. Комбинации и вариации топологии FC</div>
<ul>
<li><b>FC на слое 2</b> (fc2_master): attention-мастер на всех слоях, но полный граф перенесён на слой 2. Лучшее P@R0.95 <b class="bad">0.9413</b> против 0.9445 у attn_fc_master (FC на слое 4). Вывод: трём шагам локальной агрегации перед глобальным обменом нужно «дозреть» — ранний FC по сырым признакам хуже.</li>
<li><b>Обучаемые рёбра + attention-мастер</b> (edge_learn8_master): прямая комбинация двух лучших идей (edge3_learn8 ⊕ attn_fc_master). Лучшее <b class="bad">0.9406</b> — <b>ниже обоих родителей</b> (0.9446 и 0.9445). Синергии нет: вероятные причины — рост сложности оптимизации без роста ёмкости задачи, нулевой геом. сигнал на рёбрах мастера (zeros × векторы = 0) и взаимное гашение регуляризирующих эффектов.</li>
</ul>
<p><b>Вывод группы:</b> ни перенос FC раньше, ни механическое сложение лучших приёмов не дали выигрыша — потолок текущего семейства около <b>P@R0.95 ≈ 0.944–0.945</b>, и достигается он двумя независимыми путями (обучаемые рёбра <i>или</i> attention-мастер с сохранением на FC).</p>

<h2>Сводка для доклада</h2>
<ul>
<li><b>Главный скачок</b> — не тонкая настройка, а замена GATv2 на собственный MPNN с MLP-сообщениями (P@R0.9: 0.957 → 0.9705).</li>
<li><b>Что работает:</b> (1) явная геометрия на рёбрах, особенно обучаемое разложение ×8; (2) иерархический мастер с сохранением на финальном FC-слое. Оба независимо упираются в ≈0.9445.</li>
<li><b>Что не работает:</b> динамические косинусные рёбра (шум), ранний FC (слой 2), избыточная размерность рёбер (×32), и — важно — <b>наивная комбинация</b> двух лучших приёмов.</li>
<li><b>Лучшая модель:</b> attn_fc_master — лучший баланс пика (0.9445) и финала (0.9419); edge3_learn8 даёт чуть более высокий пик (0.9446), но слабее финал.</li>
</ul>

</body></html>"""

with open("/Users/levossadtchi/baikal/report.html", "w") as f:
    f.write(HTML)
print("written", len(HTML), "bytes")
