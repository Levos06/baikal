# -*- coding: utf-8 -*-
"""Перекрёстные разбивки по готовому дампу: не длина ли трека стоит за горбом по энергии."""
import numpy as np
d = np.load("breakdown_lad_tr_s0.npz")
err, ene, lng, typ = d["err"], d["energy"], d["length"], d["typ"]
NAMES = {0: "nuatm", 1: "nue2"}

def q(v):
    return np.quantile(v, [0.5, 0.9]) if len(v) else (np.nan, np.nan)

eb = [0, 100, 300, 1000, 3000, 10000, 30000, 1e9]
print("Длина трека и состав по типам внутри энергетических полос")
print(f"{'энергия':>14} {'событий':>8} {'длина q50':>10} {'длина q10':>10} {'доля nuatm':>11} {'ошибка q50':>11}")
for lo, hi in zip(eb[:-1], eb[1:]):
    m = (ene >= lo) & (ene < hi)
    if m.sum() == 0:
        continue
    name = f"{lo:g}-{hi:g}" if hi < 1e8 else f">{lo:g}"
    print(f"{name:>14} {m.sum():8d} {np.median(lng[m]):10.1f} {np.quantile(lng[m],0.1):10.1f} "
          f"{(typ[m]==0).mean():11.3f} {np.median(err[m]):11.3f}")

print("\nОшибка от энергии ВНУТРИ одной полосы длины (150-250 м) — длина выровнена")
band = (lng >= 150) & (lng < 250)
print(f"{'энергия':>14} {'событий':>8} {'медиана':>9} {'90 %':>8}")
for lo, hi in zip(eb[:-1], eb[1:]):
    m = band & (ene >= lo) & (ene < hi)
    if m.sum() < 20:
        continue
    a, b = q(err[m])
    name = f"{lo:g}-{hi:g}" if hi < 1e8 else f">{lo:g}"
    print(f"{name:>14} {m.sum():8d} {a:9.3f} {b:8.3f}")

print("\nОшибка от длины трека ВНУТРИ типа")
lb = [0, 100, 150, 200, 250, 300, 1e9]
print(f"{'длина':>12} " + " ".join(f"{NAMES[t]+' q50':>12} {NAMES[t]+' N':>10}" for t in (0, 1)))
for lo, hi in zip(lb[:-1], lb[1:]):
    row = f"{(f'{lo}-{hi} м' if hi < 1e8 else f'>{lo} м'):>12} "
    for t in (0, 1):
        m = (lng >= lo) & (lng < hi) & (typ == t)
        row += f"{(np.median(err[m]) if m.sum() else np.nan):12.3f} {m.sum():10d}"
    print(row)

print("\nДлина трека по типам: q10 / q50 / q90, м")
for t in (0, 1):
    v = lng[typ == t]
    print(f"  {NAMES[t]:>6}: {np.quantile(v,0.1):6.1f} {np.median(v):6.1f} {np.quantile(v,0.9):6.1f}  (событий {len(v)})")
