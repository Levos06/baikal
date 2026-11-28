#!/usr/bin/env python3
"""Контроль ДО прогона: осмысленна ли цель «время активации хита».

Цель, которую я собираюсь дать сети: геометрическое время прихода света от истинного трека,
g_i = (s_i + K·ρ_i)/c, центрированное по событию (так уходит неизвестное t₀). Опасность очевидна и
проверяется здесь: измеренное время t_i сеть и так получает на входе, и если центрированное g почти
совпадает с центрированным t, то цель — почти тождественное отображение входа, и подсказка ничему не учит.

Считаются три числа на сигнальных хитах кат-событий val:
  1. разброс центрированного g (сколько в цели вообще сигнала);
  2. разброс остатка (t−g) после центрирования — это задержка рассеяния, то есть то, чего в g нет;
  3. доля дисперсии g, которую объясняет центрированное t (R²): близко к 1 — цель тривиальна.
"""
import glob
import os

import numpy as np
import torch

DATA = "/home/levos/experiments/data_direction_cut/val"
R0 = "/home/levos/experiments/2026-10-24_track_point/r0_val.npz"
NORM_STD = np.array([1385.5889, 40.128475, 39.014675, 154.53514], dtype=np.float64)
C = 0.299792458          # м/нс
N_REF = 1.37             # групповой показатель, как в модели времени METHOD.md
K = np.sqrt(N_REF ** 2 - 1.0)

d = np.load(R0)
r0_all, n_all = d["r0"].astype(np.float64), d["n"].astype(np.float64)

gs, res, ts, nev = [], [], [], 0
for p in sorted(glob.glob(os.path.join(DATA, "*.pt")))[:2]:
    for ev in torch.load(p, weights_only=False):
        eid = int(ev.eid)
        r0, n = r0_all[eid], n_all[eid]
        if np.isnan(r0[0]):
            continue
        sig = (ev.y.numpy() == 1)
        if sig.sum() < 4:
            continue
        raw = ev.x[:, 1:5].numpy().astype(np.float64) * NORM_STD
        t, pos = raw[sig, 0], raw[sig, 1:4]
        n = n / np.linalg.norm(n)
        dp = pos - r0
        s = dp @ n
        rho = np.linalg.norm(dp - s[:, None] * n[None, :], axis=1)
        g = (s + K * rho) / C
        gc, tc = g - g.mean(), t - t.mean()
        gs.append(gc)
        ts.append(tc)
        res.append((tc - gc))
        nev += 1

gs, ts, res = np.concatenate(gs), np.concatenate(ts), np.concatenate(res)
ss_tot = float(np.var(gs))
ss_res = float(np.var(gs - ts))
print(f"событий {nev}, сигнальных хитов {len(gs)}")
print(f"центрированное g: СКО {gs.std():.2f} нс, межквартиль {np.percentile(gs,75)-np.percentile(gs,25):.2f} нс")
print(f"центрированное t: СКО {ts.std():.2f} нс")
print(f"остаток t−g (задержка рассеяния, центрированная): СКО {res.std():.2f} нс, "
      f"медиана {np.median(res):.2f}, 90% {np.percentile(res,90):.2f}")
print(f"доля дисперсии g, объяснённая центрированным t: R² = {1 - ss_res/ss_tot:.3f}")
print(f"корреляция g и t: {np.corrcoef(gs, ts)[0,1]:.3f}")

# ---- приписка (29.10, после первого запуска): цель «центрированное g» оказалась почти тождественной
# (R² = 0.987 по входному времени), поэтому проверяется второй вариант цели — сам остаток δ (задержка),
# и насколько он сам по себе предсказуем из геометрии (расстояние хита до трека ρ).
rhos = []
for p in sorted(glob.glob(os.path.join(DATA, "*.pt")))[:2]:
    for ev in torch.load(p, weights_only=False):
        eid = int(ev.eid)
        r0, n = r0_all[eid], n_all[eid]
        if np.isnan(r0[0]):
            continue
        sig = (ev.y.numpy() == 1)
        if sig.sum() < 4:
            continue
        raw = ev.x[:, 1:5].numpy().astype(np.float64) * NORM_STD
        pos = raw[sig, 1:4]
        n = n / np.linalg.norm(n)
        dp = pos - r0
        s = dp @ n
        rhos.append(np.linalg.norm(dp - s[:, None] * n[None, :], axis=1))
rhos = np.concatenate(rhos)
print()
print(f"ρ (расстояние хита до истинного трека): медиана {np.median(rhos):.1f} м, "
      f"СКО {rhos.std():.1f} м, 90% {np.percentile(rhos,90):.1f} м")
A = np.vstack([np.ones_like(rhos), rhos, rhos ** 2]).T
coef, *_ = np.linalg.lstsq(A, res, rcond=None)
print(f"доля дисперсии остатка δ, объяснённая ρ (квадратичной подгонкой): "
      f"R² = {1 - np.var(res - A @ coef) / np.var(res):.3f}")
