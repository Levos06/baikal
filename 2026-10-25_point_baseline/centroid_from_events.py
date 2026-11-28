"""Центр масс сигнальных хитов как точка трека — бейзлайн Плотникова, на наших событиях.

Четыре варианта точки × две метрики, на тех же 16 000 событиях val, кат по истине:
  точка: центр масс ИСТИННЫХ сигнальных хитов | центр масс хитов, оставленных фильтром;
  направление: истинное | предсказанное сетью;
  метрика: расстояние между прямыми (как в нашей потере) и поперечный промах до истинной прямой.

Второе число — то, что у Плотникова называется reference-point transverse distance; первое — «ошибка линии».
Запуск: python3 centroid_from_events.py
"""
import glob
import os
import re
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

sys.path.insert(0, "/home/levos/experiments/2026-10-21_soft_filter_direction")
from train_direction import (DATA_DIR, STATS_PATH, DirLoopedMPNN, filter_batch,  # noqa: E402
                             load_signal_noise, run_batch, with_k_edges)

N_EV = 16000
TAG, MODEL_DIR = "dir_softfilter_s0", "/home/levos/experiments/2026-10-21_soft_filter_direction"
R0_NPZ = "/home/levos/experiments/2026-10-24_track_point/r0_val.npz"
NORM_XYZ = np.array([40.128475, 39.014675, 154.53514])
dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def line_dist(p1, n1, p2, n2):
    cr = np.cross(n1, n2)
    nc = np.linalg.norm(cr)
    dp = p1 - p2
    if nc > 1e-3:
        return abs(float(dp @ cr)) / nc
    return float(np.linalg.norm(np.cross(dp, n2)))


def transverse(p, rt, nt):
    """Поперечный промах точки до истинной прямой — без скидки за скос."""
    return float(np.linalg.norm(np.cross(p - rt, nt)) / np.linalg.norm(nt))


def main():
    events = []
    for p in sorted(glob.glob(os.path.join(DATA_DIR, "val", "*.pt"))):
        events.extend(torch.load(p, weights_only=False))
    fixed = set(np.random.default_rng(0).choice(len(events), size=4800, replace=False).tolist())
    rest = np.array([i for i in range(len(events)) if i not in fixed])
    pick = np.sort(np.random.default_rng(21).choice(rest, size=N_EV, replace=False))
    ev = [with_k_edges(events[i]) for i in pick]
    for k, d in enumerate(ev):
        d.idx = torch.tensor([k])
    nsig = np.array([int((d.y == 1).sum()) for d in ev])
    nstr = np.array([len({(round(a / 0.03), round(c / 0.03))
                          for a, c in d.x[d.y == 1][:, 2:4].tolist()}) for d in ev])
    cut = (nsig > 8) & (nstr >= 2)
    lab = np.load(R0_NPZ)
    r0_true = lab["r0"][np.array([int(d.eid) for d in ev])]
    print(f"событий {N_EV}, в кате {cut.sum()}", flush=True)

    st = torch.load(STATS_PATH, weights_only=True)
    means, stds = st["means"].to(dev), st["stds"].to(dev)
    hdr = open(f"{MODEL_DIR}/train_{TAG}.log", encoding="utf-8").readline()
    g = lambda k, dd="": (re.search(rf"{k}=(\S+)", hdr) or [None, dd])[1]  # noqa: E731
    m = DirLoopedMPNN(int(g("layers")), int(g("loops")), in_ch=25 if g("centered") == "True" else 21,
                      aux_hit=float(g("aux_hit", "0")) > 0, nll=g("nll") == "True", fc=g("fc", "last"),
                      fc_period=int(g("fc_period", "0")), phys_edges=g("phys_edges") == "True").to(dev)
    m.load_state_dict(torch.load(f"{MODEL_DIR}/checkpoints/best_{TAG}.pt", map_location=dev))
    m.eval()
    fm = load_signal_noise(g("filter"), dev)
    thr = float(g("filter_thr", "0.5"))

    n_pred = np.full((N_EV, 3), np.nan)
    c_kept = np.full((N_EV, 3), np.nan)
    with torch.no_grad():
        for b in DataLoader(ev, batch_size=32, shuffle=False):
            fb, _ = filter_batch(fm, b.clone(), dev, means, stds, thr)
            if fb is None:
                continue
            for dd in fb.to_data_list():
                c_kept[int(dd.idx)] = (dd.x[:, 2:5].numpy().astype(np.float64) * NORM_XYZ).mean(0)
            _, res = run_batch(m, fb, dev, means, stds, centered=g("centered") == "True")
            o = (res[0] if isinstance(res, tuple) else res)[-1]
            n_pred[fb.idx.cpu().numpy()] = F.normalize(o[:, :3], dim=1).cpu().numpy()
    print("сеть прошла", flush=True)

    res = {k: [] for k in ("ист_ист_л", "ист_ист_п", "фильтр_ист_л", "фильтр_ист_п",
                           "фильтр_сеть_л", "фильтр_сеть_п")}
    for i in np.where(cut)[0]:
        if np.isnan(r0_true[i, 0]) or np.isnan(c_kept[i, 0]) or np.isnan(n_pred[i, 0]):
            continue
        d = ev[i]
        nt = d.n.view(3).numpy().astype(np.float64); nt /= np.linalg.norm(nt)
        rt = r0_true[i].astype(np.float64)
        c_true = (d.x[d.y == 1][:, 2:5].numpy().astype(np.float64) * NORM_XYZ).mean(0)
        ck, npd = c_kept[i], n_pred[i]
        res["ист_ист_л"].append(line_dist(c_true, nt, rt, nt))
        res["ист_ист_п"].append(transverse(c_true, rt, nt))
        res["фильтр_ист_л"].append(line_dist(ck, nt, rt, nt))
        res["фильтр_ист_п"].append(transverse(ck, rt, nt))
        res["фильтр_сеть_л"].append(line_dist(ck, npd, rt, nt))
        res["фильтр_сеть_п"].append(transverse(ck, rt, nt))

    names = {"ист_ист": "центр масс ИСТИННЫХ сигнальных хитов, направление истинное",
             "фильтр_ист": "центр масс хитов ПОСЛЕ ФИЛЬТРА, направление истинное",
             "фильтр_сеть": "центр масс хитов ПОСЛЕ ФИЛЬТРА, направление от сети"}
    print()
    for k, nm in names.items():
        l = np.array(res[k + "_л"]); p = np.array(res[k + "_п"])
        print(f"{nm}:")
        print(f"   расстояние между прямыми: q50 {np.median(l):5.1f} м, q68 {np.percentile(l, 68):5.1f} м, "
              f"q90 {np.percentile(l, 90):5.1f} м")
        print(f"   поперечный промах:        q50 {np.median(p):5.1f} м, q68 {np.percentile(p, 68):5.1f} м, "
              f"q90 {np.percentile(p, 90):5.1f} м")
    print("\nдля сравнения: подгонка по временам 27.0 м (q50), сеть с членом r0 50.4 м,")
    print("у Плотникова центр масс q50 11.58 м / q68 17.37 м")


if __name__ == "__main__":
    main()
