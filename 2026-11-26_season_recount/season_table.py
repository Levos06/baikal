#!/usr/bin/env python3
# Пересчёт всех чисел статьи ICPPA по сезонам из поэвентных дампов 2026-11-26_season_recount.
# Порядок сетей и статусы — как в таблице tab:main; контроль протокола — совпадение
# объединённых медиан с прежними дампами v2 (NOTES.md, критерий 0.005).
import sys, glob, os
import numpy as np

D = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
OLD = {  # прежние дампы v2 (смешанная валидация) для контроля протокола
    "lad_s0": "/tmp/v2_lad0.npz", "pl": "/tmp/v2_pl.npz", "pt": "/tmp/v2_pt.npz",
    "tp3": "/tmp/v2_tp3.npz", "tres": "/tmp/v2_tres.npz", "tptres": "/tmp/v2_tptres.npz",
}
NAME = {"lad_s0": "no point head (control)", "pl": "skew-lines distance",
        "pt": "transverse miss", "tp3": "three points (K=3)",
        "tres": "t_res (no point head)", "tptres": "three points + t_res"}

def med(x):
    return float(np.median(x))

def load(tag):
    p = os.path.join(D, f"dump_{tag}.npz")
    if not os.path.exists(p):
        return None
    return dict(np.load(p))

def block(z, mask):
    """медианы угла и промаха по маске; без промаха для сетей без головы точки"""
    ang = med(z["ang"][mask])
    mi = med(z["miss"][mask]) if "miss" in z else float("nan")
    return ang, mi

BINS = [(0, 100), (100, 150), (150, 200), (200, 300), (300, 10 ** 6)]

def len_bins(z, mask):
    lens = z["lens"]
    out = []
    for lo, hi in BINS:
        m = mask & (lens >= lo) & (lens < hi) & np.isfinite(lens)
        out.append((med(z["ang"][m]) if m.sum() else np.nan, int(m.sum())))
    return out

nets = ["lad_s0", "pl", "pt", "tp3", "tres", "tptres"]
Z = {t: load(t) for t in nets}

print("=== 0. Контроль протокола: все сезоны vs прежние дампы v2 ===")
for t in nets:
    z, o = Z[t], (np.load(OLD[t]) if t in OLD and os.path.exists(OLD[t]) else None)
    if z is None or o is None:
        print(f"{t}: нет данных для сравнения")
        continue
    da = med(z["ang"]) - med(o["ang"])
    line = f"{t}: угол все {med(z['ang']):.4f} vs {med(o['ang']):.4f} (Δ={da:+.4f})"
    if "miss" in z and "miss" in o:
        line += f"; промах {med(z['miss']):.4f} vs {med(o['miss']):.4f} (Δ={med(z['miss'])-med(o['miss']):+.4f})"
    ok = abs(da) < 0.005
    print(line + ("  ✓" if ok else "  ✗ ПРЕВЫШЕНИЕ 0.005"))

print("\n=== 1. Состав сезонов (события после фильтра, с r0) ===")
z0 = Z["tptres"]
for s in (2019, 2020, 2021):
    m = z0["season"] == s
    print(f"  сезон {s}: {m.sum()} событий (nuatm {((z0['typ']==0)&m).sum()}, nue2 {((z0['typ']==1)&m).sum()})")
print(f"  все: {len(z0['season'])}")

print("\n=== 2. Таблица: медианный угол / промах по сезонам и типам ===")
hdr = f"{'сеть':26s} | {'season':6s} | {'ang nue2':>8s} {'ang nuatm':>9s} {'ang all':>8s} | {'miss nue2':>9s} {'miss nuatm':>10s} {'miss all':>9s}"
print(hdr)
for t in nets:
    z = Z[t]
    if z is None:
        continue
    for s in ("all", 2019, 2020, 2021):
        base = np.ones(len(z["ang"]), bool) if s == "all" else z["season"] == s
        a2, m2 = block(z, base & (z["typ"] == 1))
        a0, m0 = block(z, base & (z["typ"] == 0))
        aa, mm = block(z, base)
        print(f"{NAME[t]:26s} | {str(s):6s} | {a2:8.3f} {a0:9.3f} {aa:8.3f} | {m2:9.3f} {m0:10.3f} {mm:9.3f}")

print("\n=== 3. Угол по проходам (медианы) ===")
for t in nets:
    z = Z[t]
    if z is None:
        continue
    for s in ("all", 2019):
        base = np.ones(len(z["ang"]), bool) if s == "all" else z["season"] == s
        pp = [med(z[f"ang_p{k}"][base]) for k in (1, 2, 3)]
        print(f"  {NAME[t]:26s} {s}: {pp[0]:.3f} -> {pp[1]:.3f} -> {pp[2]:.3f}")

print("\n=== 4. Длина трека, 2019: медианный угол в 5 бинах ===")
for t in ("lad_s0", "tptres"):
    z = Z[t]
    base = z["season"] == 2019
    bb = len_bins(z, base)
    print(f"  {NAME[t]:26s}: " + "  ".join(f"{v:.2f}°({n})" for v, n in bb))

print("\n=== 5. Промах <100 м, 2019: tptres vs tp3 ===")
for t in ("tp3", "tptres"):
    z = Z[t]
    m = (z["season"] == 2019) & (z["lens"] < 100) & np.isfinite(z["lens"])
    print(f"  {NAME[t]:26s}: {med(z['miss'][m]):.3f} м (n={m.sum()})")

print("\n=== 6. Голова t_res: медиана |Δt| по сигнальным хитам ===")
for t in ("tres", "tptres"):
    z = Z[t]
    te = z["tres_ev"]
    for s in ("all", 2019):
        m = np.ones(len(te), bool) if s == "all" else z["season"] == s
        print(f"  {NAME[t]:26s} {s}: {np.nanmedian(te[m]):.3f} нс")
