#!/usr/bin/env python3
"""Кто такие «трековые» и «каскадные» хиты в терминах типов событий. typ: 0 = nuatm, 1 = nue2."""
import numpy as np
d = np.load("tres_val.npz"); t = np.load("types_val.npz")
lab, ev, tres = d["lab"], d["ev_i"], d["tres"]
typ = t["typ"][ev]                       # тип события, разнесённый по хитам
for code, name in ((0, "nuatm (атмосферные, мюонный трек)"), (1, "nue2 (электронные)")):
    m = typ == code
    n_ev = (t["typ"] == code).sum()
    trk, cas, noi = (lab[m] < 0), (lab[m] > 0), (lab[m] == 0)
    sig = ~noi
    print(f"\n=== {name}: событий {n_ev} ({100*n_ev/len(t['typ']):.1f} %), хитов {m.sum()} ===")
    print(f"  из них шум {100*noi.mean():5.1f} % | черенковские трековые {100*trk.mean():5.1f} % "
          f"| каскадные {100*cas.mean():5.1f} %")
    print(f"  среди СИГНАЛЬНЫХ: трековых {100*trk.sum()/sig.sum():5.1f} %, каскадных {100*cas.sum()/sig.sum():5.1f} %")
    if trk.sum():
        print(f"  медиана |t_res|: трековые {np.median(np.abs(tres[m][trk])):6.2f} нс", end="")
    if cas.sum():
        print(f" | каскадные {np.median(np.abs(tres[m][cas])):6.2f} нс")

print("\n=== сколько событий вообще содержит хоть один трековый хит ===")
has_trk = np.zeros(len(t["typ"]), bool)
np.logical_or.at(has_trk, ev, lab < 0)
for code, name in ((0, "nuatm"), (1, "nue2")):
    m = t["typ"] == code
    print(f"  {name:6s}: {100*has_trk[m].mean():5.1f} % событий с трековыми хитами "
          f"(медиана числа трековых хитов в событии "
          f"{np.median(np.bincount(ev, weights=(lab<0).astype(float), minlength=len(t['typ']))[m]):.0f})")
