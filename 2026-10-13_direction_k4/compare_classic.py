"""Классическая реконструкция nue2 (baikal_reco.h5) против нашей сети — по числу гирлянд с сигналом.
Расшифровка колонок reco_ev проверена на истине (13–14.10): θ = 180° − кол.9, φ = кол.8."""
import h5py
import numpy as np

f = h5py.File("/home3/ivkhar/Baikal/data/h5s/baikal_reco.h5", "r")
g = f["nue2"]


def get(k, p):
    o = g[k][p]
    return (o["data"] if isinstance(o, h5py.Group) else o)[:]


def vec(th, ph):
    th, ph = np.radians(th), np.radians(ph)
    return np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], 1)


E, S, REC = [], [], []
for p in sorted(g["reco_ev"].keys())[:60]:
    R, P = get("reco_ev", p).astype(float), get("prime_prty", p).astype(float)
    es = g["raw"]["ev_starts"][p]["data"][:]
    lab = g["raw"]["labels"][p]["data"][:]
    ch = g["raw"]["channels"][p]["data"][:]
    E.append(np.degrees(np.arccos(np.clip((vec(180 - R[:, 9], R[:, 8]) * vec(P[:, 0], P[:, 1])).sum(1), -1, 1))))
    for i in range(len(R)):
        s = lab[es[i]:es[i + 1]] != 0
        S.append(len(np.unique(ch[es[i]:es[i + 1]][s] // 36)) if s.any() else 0)
    REC.append(R[:, 9] > 0)
E, S, REC = np.concatenate(E), np.array(S), np.concatenate(REC)
print(f"классика, nue2: событий {len(E)}, с результатом реконструкции {REC.mean():.1%}")
d = np.load("/home/levos/experiments/2026-10-13_direction_k4/dir_errors_dir_finetune_snap.npz")
m2 = d["ty"] == 1
print(f"{'гирлянд':10s} {'классика доля':>14s} {'медиана':>8s} {'68%':>6s} | {'сеть nue2 доля':>15s} {'медиана':>8s}")
for name, ck, nk in [("1", S == 1, d["nstr"] == 1), ("2", S == 2, d["nstr"] == 2), ("3", S == 3, d["nstr"] == 3),
                     ("4+", S >= 4, d["nstr"] >= 4), ("все", S >= 0, d["nstr"] >= 0)]:
    ck = ck & REC
    nm = nk & m2
    print(f"  {name:8s} {ck.sum() / REC.sum():14.1%} {np.median(E[ck]):8.1f} {np.percentile(E[ck], 68):6.1f} | "
          f"{nm.sum() / m2.sum():15.1%} {np.median(d['err'][nm]):8.1f}")
