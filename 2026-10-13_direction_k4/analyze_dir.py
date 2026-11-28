"""Откуда берётся угловая ошибка: по корзинам «наблюдаемости» события.
Сеть — лучший чекпоинт прогона; эталон — формула линейной подгонки r(t) по ИСТИННЫМ
сигнальным хитам (направление ∝ Σ(t−t̄)(r−r̄)) на тех же событиях."""
import glob
import sys
import numpy as np
import torch
from torch_geometric.loader import DataLoader

sys.path.insert(0, "/home/levos/experiments/2026-10-13_direction_k4")
from train_direction import DirLoopedMPNN, run_batch, with_k_edges, angle_rad, STATS_PATH  # noqa

tag, n_ev = sys.argv[1], int(sys.argv[2])
torch.set_num_threads(6)
STD = np.array([1385.5889, 40.128475, 39.014675, 154.53514])
st = torch.load(STATS_PATH, weights_only=True)
dev = torch.device("cpu")
m = DirLoopedMPNN(2, 3, in_ch=25, aux_hit="finetune" in tag)
m.load_state_dict(torch.load(f"checkpoints/best_{tag}.pt", map_location="cpu"))
m.eval()

ev = []
for p in sorted(glob.glob("/home/levos/experiments/data_direction_nu/val/*.pt")):
    ev.extend(torch.load(p, weights_only=False))
pick = np.random.default_rng(1).choice(len(ev), n_ev, replace=False)
ev = [with_k_edges(ev[i]) for i in np.sort(pick)]

rows = []
for d in ev:
    s = (d.y == 1).numpy()
    x = d.x.numpy().astype(np.float64)
    strings = len({(round(a / 0.03), round(b / 0.03)) for a, b in x[s][:, 2:4]}) if s.any() else 0
    lf = np.nan
    if s.sum() >= 2:
        t = x[s, 1] * STD[0]; r = x[s, 2:5] * STD[1:]
        v = ((t - t.mean())[:, None] * (r - r.mean(0))).sum(0)
        if np.linalg.norm(v) > 0:
            lf = np.degrees(np.arccos(np.clip(v @ d.n[0].numpy() / np.linalg.norm(v), -1, 1)))
    rows.append((int(s.sum()), strings, float(d.energy), int(d.typ), lf))
err, per_pass = [], []
with torch.no_grad():
    for b in DataLoader(ev, batch_size=32):
        bb, res = run_batch(m, b, dev, st["means"], st["stds"], centered=True)
        outs = res[0] if isinstance(res, tuple) else res
        err.append(torch.rad2deg(angle_rad(outs[-1], bb.n)).numpy())
        per_pass.append(np.stack([torch.rad2deg(angle_rad(o, bb.n)).numpy() for o in outs], 1))
err = np.concatenate(err); per_pass = np.concatenate(per_pass)
nsig, nstr, en, ty, lf = (np.array(c) for c in zip(*rows))
np.savez(f"dir_errors_{tag}.npz", err=err, per_pass=per_pass, nsig=nsig, nstr=nstr, en=en, ty=ty, lf=lf)


def table(name, groups):
    print(f"\n{name:22s} {'доля':>6s} {'сеть':>7s} {'формула':>8s}   (медианы, градусы)")
    for label, mk in groups:
        if mk.sum() < 30:
            continue
        print(f"  {label:20s} {mk.mean():6.1%} {np.median(err[mk]):7.1f} {np.nanmedian(lf[mk]):8.1f}")


print(f"{tag}: событий {n_ev}, медиана сети {np.median(err):.1f}°, формулы {np.nanmedian(lf):.1f}°")
table("гирлянд с сигналом", [(f"{k}", nstr == k) for k in (1, 2, 3)] + [("4+", nstr >= 4)])
table("сигнальных хитов", [("0–1", nsig <= 1), ("2–3", (nsig >= 2) & (nsig <= 3)), ("4–5", (nsig >= 4) & (nsig <= 5)),
                           ("6–9", (nsig >= 6) & (nsig <= 9)), ("10–19", (nsig >= 10) & (nsig <= 19)), ("20+", nsig >= 20)])
for k, nm in [(0, "nuatm"), (1, "nue2")]:
    table(f"энергия, {nm}, ГэВ", [(f"{lo:g}–{hi:g}", (ty == k) & (en >= lo) & (en < hi))
                                  for lo, hi in [(10, 100), (100, 1e3), (1e3, 1e4), (1e4, 1e5), (1e5, 1e9)]])
good = (nstr >= 3) & (nsig >= 8)
print(f"\n«хорошие» события (≥3 гирлянд и ≥8 сигнальных хитов): доля {good.mean():.1%}, "
      f"сеть {np.median(err[good]):.1f}°, формула {np.nanmedian(lf[good]):.1f}°")
print("по проходам, все события:", " / ".join(f"{np.median(per_pass[:, k]):.1f}" for k in range(per_pass.shape[1])))
