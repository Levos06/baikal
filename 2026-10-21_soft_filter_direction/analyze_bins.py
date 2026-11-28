"""Копия 2026-10-13_direction_k4/analyze_bins.py; отличие — порог фильтра берётся из лога прогона (там был зашит 0.5).
PLAN §14 п. 5: где сидит ошибка направления у лучших моделей — по корзинам наблюдаемости.

Архитектура и схема (фильтр, физические рёбра, σ) — из заголовка лога прогона; чекпоинт — best_{tag}.pt.
События: val, но НЕ из фиксированной выборки 4800, по которой выбирался чекпоинт.
Корзины считаются по ИСТИННЫМ сигнальным хитам исходного события (до фильтра):
число гирлянд с сигналом, энергия, кат Ивана Вячеславовича (> 8 сигнальных хитов на ≥ 2 гирляндах).
События, выброшенные фильтром (< 2 хитов), не имеют предсказания — их доля показана отдельно.
Запуск: python3 analyze_bins.py N_EVENTS TAG [TAG ...]   (результаты — bins_{tag}_{N}.npz)
"""
import glob
import os
import re
import sys

import numpy as np
import torch
from torch_geometric.loader import DataLoader

sys.argv, ARGS = sys.argv[:1], sys.argv[1:]
from train_direction import (DATA_DIR, DirLoopedMPNN, STATS_PATH, angle_rad, filter_batch,  # noqa: E402
                             load_signal_noise, run_batch, with_k_edges)

N_EV, TAGS = int(ARGS[0]), ARGS[1:]
dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
st = torch.load(STATS_PATH, weights_only=True)
means, stds = st["means"].to(dev), st["stds"].to(dev)

events = []
for p in sorted(glob.glob(os.path.join(DATA_DIR, "val", "*.pt"))):
    events.extend(torch.load(p, weights_only=False))
fixed = set(np.random.default_rng(0).choice(len(events), size=4800, replace=False).tolist())  # как fixed_val_set
rest = np.array([i for i in range(len(events)) if i not in fixed])
pick = np.sort(np.random.default_rng(21).choice(rest, size=N_EV, replace=False))
ev = [with_k_edges(events[i]) for i in pick]
for k, d in enumerate(ev):
    d.idx = torch.tensor([k])

# истинная наблюдаемость каждого события — до фильтра
nsig = np.array([int((d.y == 1).sum()) for d in ev])
nstr = np.array([len({(round(a / 0.03), round(c / 0.03)) for a, c in d.x[d.y == 1][:, 2:4].tolist()}) for d in ev])
energy = np.array([float(d.energy) for d in ev])
typ = np.array([int(d.typ) for d in ev])
cut = (nsig > 8) & (nstr >= 2)
print(f"событий {N_EV}; энергия: мин {energy.min():.3g}, медиана {np.median(energy):.3g}, макс {energy.max():.3g}; "
      f"кат проходят {cut.mean():.1%}", flush=True)


def header(tag):
    hdr = open(f"train_{tag}.log", encoding="utf-8").readline()
    return lambda k, d="": (re.search(rf"{k}=(\S+)", hdr) or [None, d])[1]


def predict(tag):
    g = header(tag)
    m = DirLoopedMPNN(int(g("layers")), int(g("loops")), in_ch=25 if g("centered") == "True" else 21,
                      aux_hit=float(g("aux_hit", "0")) > 0, nll=g("nll") == "True", fc=g("fc", "last"),
                      fc_period=int(g("fc_period", "0")), phys_edges=g("phys_edges") == "True").to(dev)
    m.load_state_dict(torch.load(f"checkpoints/best_{tag}.pt", map_location=dev))
    m.eval()
    fm = load_signal_noise(g("filter"), dev) if g("filter", "None") != "None" else None
    err, sig = np.full(N_EV, np.nan), np.full(N_EV, np.nan)
    with torch.no_grad():
        for b in DataLoader(ev, batch_size=32, shuffle=False):
            if fm is not None:
                b, _ = filter_batch(fm, b, dev, means, stds, float(g("filter_thr", "0.5")))   # порог — из лога прогона
                if b is None:
                    continue
            bb, res = run_batch(m, b, dev, means, stds, centered=g("centered") == "True")
            o = (res[0] if isinstance(res, tuple) else res)[-1]
            i = bb.idx.cpu().numpy()
            err[i] = torch.rad2deg(angle_rad(o[:, :3], bb.n)).cpu().numpy()
            if o.size(1) == 4:
                sig[i] = np.degrees(np.sqrt(np.exp(o[:, 3].double().clamp(-12, 4).cpu().numpy())))
    return err, sig


def row(name, mask, err):
    e = err[mask]
    ok = ~np.isnan(e)
    med = f"{np.median(e[ok]):6.1f}°" if ok.any() else "     —"
    return f"  {name:22s} {mask.mean():6.1%} {med}   выброшено {1 - ok.mean():5.1%}"


for tag in TAGS:
    err, sig = predict(tag)
    np.savez(f"bins_{tag}_{N_EV}.npz", err=err, sig=sig, nsig=nsig, nstr=nstr, energy=energy, typ=typ, cut=cut,
             idx=pick)
    print(f"\n=== {tag}: медиана по событиям с предсказанием {np.nanmedian(err):.2f}°, "
          f"выброшено фильтром {np.isnan(err).mean():.1%}")
    print("  корзина                 доля  медиана")
    print("  -- гирлянд с истинным сигналом")
    for k in (0, 1, 2, 3):
        print(row(f"{k}", nstr == k, err))
    print(row("4+", nstr >= 4, err))
    print("  -- кат > 8 сигнальных хитов на ≥ 2 гирляндах")
    print(row("проходит", cut, err))
    print(row("не проходит", ~cut, err))
    print("  -- энергия (как в данных)")
    q = np.quantile(energy, [0, .2, .4, .6, .8, 1])
    for a, c in zip(q[:-1], q[1:]):
        print(row(f"{a:.3g}–{c:.3g}", (energy >= a) & (energy <= c), err))
    print("  -- тип, внутри ката")
    for k, n in ((0, "nuatm"), (1, "nue2")):
        print(row(f"{n}, все", typ == k, err))
        print(row(f"{n}, в кате", (typ == k) & cut, err))
    if not np.isnan(sig).all():
        print("  -- σ внутри ката: оставить долю самых уверенных")
        e, s = err[cut], sig[cut]
        o = np.argsort(s)
        for f in (0.1, 0.3, 0.5, 1.0):
            k = max(1, int(f * len(o)))
            print(f"  {f:4.0%}: {np.nanmedian(e[o[:k]]):5.1f}°")
