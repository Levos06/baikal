"""Кат по ПРЕДСКАЗАННЫМ хитам вместо истинных — чтобы наши числа стали сопоставимы с числами Гриши
Плотникова (`2026-10-25_plotnikov/MODEL_CARD.md`: «at least 8 predicted-signal hits with p>=0.70 on at
least 2 strings»). Обучения нет: один проход по тем же 16 000 событий val на готовых весах.

Отличие от `analyze_bins.py` (2026-10-13_direction_k4) только в одном: кроме истинных сигнальных хитов
считаются ПРЕДСКАЗАННЫЕ классификатором сигнал/шум, и медиана берётся по трём катам — по правде
(контроль, обязан совпасть с известными числами) и по предсказанию с порогами 0.70 и 0.50.
Вход сети НЕ меняется: хиты фильтруются тем же порогом, что при обучении (из заголовка лога).

Запуск: python3 cut_as_plotnikov.py N_EVENTS TAG [TAG ...]   (результат — cutpred_{tag}_{N}.npz)
"""
import glob
import os
import re
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

sys.argv, ARGS = sys.argv[:1], sys.argv[1:]
from train_direction import (DATA_DIR, DirLoopedMPNN, STATS_PATH, add_features_21_norm,  # noqa: E402
                             angle_rad, append_master_vertex, filter_batch, load_signal_noise,
                             run_batch, with_k_edges)

N_EV, TAGS = int(ARGS[0]), ARGS[1:]
dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
st = torch.load(STATS_PATH, weights_only=True)
means, stds = st["means"].to(dev), st["stds"].to(dev)

# ── те же события, что в analyze_bins.py: не из фиксированной выборки 4800, тот же rng(21) ───────────
events = []
for p in sorted(glob.glob(os.path.join(DATA_DIR, "val", "*.pt"))):
    events.extend(torch.load(p, weights_only=False))
fixed = set(np.random.default_rng(0).choice(len(events), size=4800, replace=False).tolist())
rest = np.array([i for i in range(len(events)) if i not in fixed])
pick = np.sort(np.random.default_rng(21).choice(rest, size=N_EV, replace=False))
ev = [with_k_edges(events[i]) for i in pick]
for k, d in enumerate(ev):
    d.idx = torch.tensor([k])

typ = np.array([int(d.typ) for d in ev])


def strings(xy):
    """Число различных гирлянд по колонкам 2:4 — ровно как в analyze_bins.py."""
    return len({(round(a / 0.03), round(c / 0.03)) for a, c in xy.tolist()})


# истинная наблюдаемость (контрольный кат)
nsig = np.array([int((d.y == 1).sum()) for d in ev])
nstr = np.array([strings(d.x[d.y == 1][:, 2:4]) for d in ev])
cut_true = (nsig > 8) & (nstr >= 2)


def header(tag):
    hdr = open(f"train_{tag}.log", encoding="utf-8").readline()
    return lambda k, d="": (re.search(rf"{k}=(\S+)", hdr) or [None, d])[1]


def predicted_counts(filter_tag, thrs):
    """Сколько хитов классификатор назвал сигналом и на скольких гирляндах — для каждого порога."""
    fm = load_signal_noise(filter_tag, dev)
    out = {t: (np.zeros(N_EV, int), np.zeros(N_EV, int)) for t in thrs}
    with torch.no_grad():
        for b in DataLoader(ev, batch_size=32, shuffle=False):
            g = add_features_21_norm(b.clone().to(dev), means, stds)
            x_f, ei, bh, nr = append_master_vertex(g)
            p = F.softmax(fm(x_f, ei, nr, return_all=True, batch_hits=bh)[-1], dim=1)[:, 1].cpu()
            assert p.numel() == b.x.size(0), f"вероятностей {p.numel()}, хитов {b.x.size(0)}"
            for j, d in enumerate(b.to_data_list()):
                pj = p[b.ptr[j]:b.ptr[j + 1]]
                i = int(d.idx)
                for t in thrs:
                    m = pj > t
                    out[t][0][i] = int(m.sum())
                    out[t][1][i] = strings(d.x[m][:, 2:4]) if int(m.sum()) else 0
    return out


def predict(tag):
    g = header(tag)
    m = DirLoopedMPNN(int(g("layers")), int(g("loops")), in_ch=25 if g("centered") == "True" else 21,
                      aux_hit=float(g("aux_hit", "0")) > 0, nll=g("nll") == "True", fc=g("fc", "last"),
                      fc_period=int(g("fc_period", "0")), phys_edges=g("phys_edges") == "True").to(dev)
    m.load_state_dict(torch.load(f"checkpoints/best_{tag}.pt", map_location=dev))
    m.eval()
    thr = float(g("filter_thr", "0.5"))
    fm = load_signal_noise(g("filter"), dev) if g("filter", "None") != "None" else None
    err = np.full(N_EV, np.nan)
    with torch.no_grad():
        for b in DataLoader(ev, batch_size=32, shuffle=False):
            if fm is not None:
                b, _ = filter_batch(fm, b, dev, means, stds, thr)
                if b is None:
                    continue
            bb, res = run_batch(m, b, dev, means, stds, centered=g("centered") == "True")
            o = (res[0] if isinstance(res, tuple) else res)[-1]
            err[bb.idx.cpu().numpy()] = torch.rad2deg(angle_rad(o[:, :3], bb.n)).cpu().numpy()
    return err


def quants(err, mask, name):
    e = err[mask]
    ok = ~np.isnan(e)
    if not ok.any():
        return f"  {name:34s}        —"
    q = np.quantile(e[ok], [0.5, 0.68, 0.95])
    return (f"  {name:34s} N={int(mask.sum()):6d}  доля {mask.mean():5.1%}  "
            f"q50/q68/q95 {q[0]:6.2f} / {q[1]:6.2f} / {q[2]:7.2f}°  без предсказания {1 - ok.mean():5.1%}")


FTAG = header(TAGS[0])("filter")
for t in TAGS[1:]:
    assert header(t)("filter") == FTAG, "у прогонов разные фильтры — считать общий кат нельзя"
print(f"фильтр хитов: {FTAG}; событий {N_EV}", flush=True)
cnt = predicted_counts(FTAG, (0.70, 0.50))
cut_p70 = (cnt[0.70][0] >= 8) & (cnt[0.70][1] >= 2)
cut_p50 = (cnt[0.50][0] >= 8) & (cnt[0.50][1] >= 2)
print(f"кат по правде проходят {cut_true.mean():.1%}; по предсказанию p>0.70 {cut_p70.mean():.1%}; "
      f"p>0.50 {cut_p50.mean():.1%}")
print(f"совпадение катов правда/p>0.70: оба {np.mean(cut_true & cut_p70):.1%}, "
      f"только правда {np.mean(cut_true & ~cut_p70):.1%}, только предсказание {np.mean(~cut_true & cut_p70):.1%}")

for tag in TAGS:
    err = predict(tag)
    np.savez(f"cutpred_{tag}_{N_EV}.npz", err=err, nsig=nsig, nstr=nstr, typ=typ, idx=pick,
             cut_true=cut_true, cut_p70=cut_p70, cut_p50=cut_p50,
             npred70=cnt[0.70][0], nstr70=cnt[0.70][1], npred50=cnt[0.50][0], nstr50=cnt[0.50][1])
    print(f"\n=== {tag}")
    print(quants(err, cut_true, "кат по правде (контроль)"))
    print(quants(err, cut_p70, "кат по предсказанию p>0.70"))
    print(quants(err, cut_p50, "кат по предсказанию p>0.50"))
    for k, n in ((0, "nuatm"), (1, "nue2")):
        print(quants(err, cut_p70 & (typ == k), f"p>0.70, {n}"))
