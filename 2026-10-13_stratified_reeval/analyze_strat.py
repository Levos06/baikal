"""Анализ пересудейства. Написан ДО того, как увидены предсказания (13.10); правила вывода —
из PLAN.md, раздел 9, и зашиты в код, а не применяются на глаз.

Метрика — та же P@R0.95 по хитам, что в обучении. Быстрая версия: хиты сортируются по
вероятности один раз на модель, бутстреп меняет только веса событий (пуассоновский бутстреп),
кривая считается накопленными суммами. Совпадение с train_loop.calculate_metrics проверяется
в начале — без этого дальше не идём.
"""
import json
import re
import sys

import numpy as np

LOOP = "/home/levos/experiments/2026-09-22_mpnn_loop_k4"
PRED = "/home/levos/experiments/2026-10-13_stratified_reeval/preds"
sys.path.insert(0, LOOP)
from train_loop import calculate_metrics  # noqa: E402

GROUPS = {
    "A_L2N3_fc": ["fclast_L2_N3", "fclast_L2_N3_seed1", "fclast_L2_N3_seed2"],
    "B_L3N3_fc": ["fclast_L3_N3", "fclast_L3_N3_seed1", "fclast_L3_N3_seed2"],
    "C_L2N3": ["loop_L2_N3", "loop_L2_N3_seed1", "loop_L2_N3_seed2"],
    "D_L6N1": ["ctrlB_L6_N1", "ctrlB_L6_N1_seed1", "ctrlB_L6_N1_seed2"],
}
COMPARISONS = [("A_L2N3_fc", "B_L3N3_fc", "два слоя против трёх"),
               ("A_L2N3_fc", "C_L2N3", "что даёт полносвязный слой"),
               ("C_L2N3", "D_L6N1", "петля против последовательной (без полносвязного)")]
TYPES = {0: "muatm", 1: "nuatm", 2: "nue2"}
# состав train в h5: всего 18 687 093, nuatm 6 194 409, nue2 1 660 424, остальное — ШАЛы
TRAIN_SHARE = {0: 10832260 / 18687093, 1: 6194409 / 18687093, 2: 1660424 / 18687093}
B_BOOT, N_OLD_SUBSETS, OLD_VAL_EVENTS, K_EPOCHS = 200, 500, 2400, 500
SE_LIMIT = 0.0005
METRICS = ["old", "muatm", "nuatm", "nue2", "mix"]


def old_best(tag, upto=1947):
    best = 0.0
    for ln in open(f"{LOOP}/train_{tag}.log", encoding="utf-8"):
        p = ln.split("|")
        if len(p) < 11:
            continue
        try:
            ep, v = int(p[0]), float(p[10])
        except ValueError:
            continue
        if ep > upto:
            break
        best = max(best, v)
    return best


class Curve:
    """Хиты одной модели, отсортированные по убыванию вероятности (один раз)."""

    def __init__(self, p, y, hit_w, ev):
        o = np.argsort(-p, kind="stable")
        self.y = y[o].astype(np.float64)
        self.hw = hit_w[o]
        self.ev = ev[o]
        ps = p[o]
        self.last = np.r_[ps[1:] != ps[:-1], True]   # последний хит каждой ступени порога

    def p_at_r(self, ev_w=None):
        w = self.hw if ev_w is None else self.hw * ev_w[self.ev]
        tp = np.cumsum(w * self.y)[self.last]
        fp = np.cumsum(w * (1 - self.y))[self.last]
        rec = np.r_[0.0, tp / tp[-1]]
        prec = np.r_[1.0, tp / np.maximum(tp + fp, 1e-300)]
        return float(np.interp(0.95, rec, prec))


def main():
    meta = np.load(f"{PRED}/_meta.npz")
    y, typ, ev = meta["y"], meta["typ"], meta["ev"]
    n_ev = int(ev.max()) + 1
    ev_typ = np.zeros(n_ev, dtype=np.int8)
    ev_typ[ev] = typ
    tags = [t for g in GROUPS.values() for t in g]
    probs = {t: np.load(f"{PRED}/{t}.npz")["p"] for t in tags}

    # кривые: по типам (вес хита 1) и смесь по составу train (вес = доля типа; событий поровну)
    curves = {}
    for t in tags:
        curves[t] = {}
        for k, name in TYPES.items():
            m = typ == k
            curves[t][name] = Curve(probs[t][m], y[m], np.ones(m.sum()), ev[m])
        mix_w = np.vectorize(TRAIN_SHARE.get)(typ).astype(np.float64)
        curves[t]["mix"] = Curve(probs[t], y, mix_w, ev)

    # 0. проверка быстрой метрики против той, что в обучении
    t0 = tags[0]
    for k, name in TYPES.items():
        m = typ == k
        ref = calculate_metrics(y[m], probs[t0][m])[2]
        mine = curves[t0][name].p_at_r()
        assert abs(ref - mine) < 1e-9, (name, ref, mine)
    print("быстрая P@R0.95 совпадает с calculate_metrics из обучения (по всем трём типам)\n")

    # 1. точечные значения
    val = {t: {"old": old_best(t), **{m: curves[t][m].p_at_r() for m in METRICS[1:]}} for t in tags}

    # 2. пуассоновский бутстреп по событиям: одни и те же веса у всех моделей → парные разности
    rng = np.random.default_rng(12345)
    boot = {t: {m: np.empty(B_BOOT) for m in METRICS[1:]} for t in tags}
    for b in range(B_BOOT):
        w = rng.poisson(1.0, n_ev).astype(np.float64)
        for t in tags:
            for m in METRICS[1:]:
                boot[t][m][b] = curves[t][m].p_at_r(w)

    # 3. шум одной старой эпохи: P@R0.95 на 2400 случайных ШАЛах
    sigma_old = {}
    mu_events = np.where(ev_typ == 0)[0]
    for t in tags:
        vals = []
        for _ in range(N_OLD_SUBSETS):
            w = np.zeros(n_ev)
            w[rng.choice(mu_events, OLD_VAL_EVENTS, replace=False)] = 1.0
            vals.append(curves[t]["muatm"].p_at_r(w))
        sigma_old[t] = float(np.std(vals))
    infl_factor = np.sqrt(2 * np.log(K_EPOCHS))

    # ---------------------------------------------------------------- вывод
    hdr = f"{'модель':22s} " + " ".join(f"{m:>7s}" for m in METRICS) + "   σ₂₄₀₀"
    print("P@R0.95: old = лучшее ≤1947 на старом val (ШАЛы, максимум по эпохам); остальное — test,")
    print("чекпоинт эпохи 1800; mix — смесь по составу train. В скобках — СКО бутстрепа.\n")
    print(hdr)
    for g, ts in GROUPS.items():
        for t in ts:
            row = " ".join(f"{val[t][m]:7.4f}" for m in METRICS)
            print(f"{t:22s} {row}   {sigma_old[t]:.4f}")
        mean = {m: np.mean([val[t][m] for t in ts]) for m in METRICS}
        sd = {m: np.std([val[t][m] for t in ts], ddof=1) for m in METRICS}
        print(f"{'  ' + g + ' среднее':22s} " + " ".join(f"{mean[m]:7.4f}" for m in METRICS))
        print(f"{'  разброс зёрен (СКО)':22s} " + " ".join(f"{sd[m]:7.4f}" for m in METRICS) + "\n")
    se_single = {m: np.mean([boot[t][m].std() for t in tags]) for m in METRICS[1:]}
    print("шум оценки одной модели (СКО бутстрепа, среднее по моделям): "
          + ", ".join(f"{m} {se_single[m]:.4f}" for m in METRICS[1:]))

    # разложение старое − новое(ШАЛы)
    print("\nРАЗЛОЖЕНИЕ «старое − новое на ШАЛах test» против предсказанного завышения отбором")
    print(f"(завышение ≈ σ₂₄₀₀ · √(2 ln {K_EPOCHS}) = σ₂₄₀₀ · {infl_factor:.2f})")
    decomp = {}
    for g, ts in GROUPS.items():
        gap = np.mean([val[t]["old"] - val[t]["muatm"] for t in ts])
        pred = np.mean([sigma_old[t] for t in ts]) * infl_factor
        decomp[g] = (gap, pred)
        print(f"  {g:12s} наблюдаемое {gap:+.4f}   предсказанное {pred:+.4f}")

    # сравнения групп по правилам
    print("\nСРАВНЕНИЯ ГРУПП (правило: реально, если диапазоны трёх зёрен не пересекаются; "
          "ложное срабатывание 10 %)")
    verdicts, too_noisy = {}, False
    for ga, gb, what in COMPARISONS:
        print(f"\n  {ga} − {gb}: {what}")
        verdicts[(ga, gb)] = {}
        for m in METRICS:
            a = [val[t][m] for t in GROUPS[ga]]
            b = [val[t][m] for t in GROUPS[gb]]
            diff = np.mean(a) - np.mean(b)
            if m == "old":
                se = float("nan")
            else:
                d = np.mean([boot[t][m] for t in GROUPS[ga]], 0) - np.mean([boot[t][m] for t in GROUPS[gb]], 0)
                se = float(d.std())
                too_noisy |= se > SE_LIMIT
            if min(a) > max(b):
                v = "A>B"
            elif max(a) < min(b):
                v = "A<B"
            else:
                v = "не различаются"
            verdicts[(ga, gb)][m] = v
            print(f"    {m:6s} разница {diff:+.4f}  шум оценки ±{se:.4f}  "
                  f"A[{min(a):.4f}–{max(a):.4f}] B[{min(b):.4f}–{max(b):.4f}]  → {v}")
        flips = [m for m in METRICS[1:]
                 if {verdicts[(ga, gb)]["old"], verdicts[(ga, gb)][m]} == {"A>B", "A<B"}]
        print("    перевернулось: " + (", ".join(flips) if flips else "нигде"))

    if too_noisy:
        print(f"\n!!! шум оценки разницы где-то больше {SE_LIMIT} — по правилу 1 выборку удвоить до выводов")
    else:
        print(f"\nправило 1 выполнено: шум оценки всех разниц не больше {SE_LIMIT}")

    json.dump({"val": val, "sigma_old": sigma_old, "decomp": decomp,
               "verdicts": {f"{a}|{b}": v for (a, b), v in verdicts.items()},
               "se_single": se_single},
              open(f"{PRED}/../summary.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
