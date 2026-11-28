"""Сколько метров по точке трека достижимо вообще — и сколько при тех же входах, что у сети.

Повод. `2026-10-24_r0_loss/eval_r0.py` дал: сеть с вторым членом потери предсказывает прямую с расстоянием
50 м до истинной. Я сравнил это с «7–14 м у подгонки» из `2026-10-24_track_point` и чуть не понёс этот
вывод на встречу. Сравнение нечестное сразу дважды: та подгонка работала (1) при ИЗВЕСТНОМ истинном
направлении и (2) по ИСТИННЫМ сигнальным хитам, а сеть предсказывает направление сама и видит хиты после
фильтра. Здесь считается честная лестница.

Три базиса на одних и тех же событиях (те же 16 000, кат по истине), метрика у всех одна — наименьшее
расстояние между предсказанной и истинной прямыми, как в потере:

  A. идеал: истинное направление + истинные сигнальные хиты — предел информации в событии;
  B. истинное направление + хиты, оставленные фильтром — цена шума и отбора хитов;
  C. направление ОТ СЕТИ + хиты, оставленные фильтром — ровно те входы, что у сети с точкой;
  C'. та же подгонка, что в C, но расстояние меряется до истинной прямой БЕЗ учёта скоса: насколько
      подогнанная точка отстоит от истинной прямой. Нужна, чтобы отделить качество подгонки от свойства
      самой метрики — у скрещивающихся прямых минимальное расстояние меньше, чем реальный промах.

Если C уже около 50 м, сеть ничего не теряет и разговор закрыт. Если C около 10–15 м, сеть не пользуется
тем, что в событии есть, и это задача про архитектуру, а не про данные.

Модель времени та же, что в `2026-10-24_track_point/label_r0.py`: t = t0 + [s + K·ρ]/c, K = √(n_g²−1).
Запуск: python3 fit_baseline.py [N_СОБЫТИЙ]
"""
import glob
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize
from torch_geometric.loader import DataLoader

N_EV = int(sys.argv[1]) if len(sys.argv) > 1 else 16000
sys.argv = sys.argv[:1]
sys.path.insert(0, "/home/levos/experiments/2026-10-21_soft_filter_direction")
from train_direction import (DATA_DIR, STATS_PATH, DirLoopedMPNN, filter_batch,  # noqa: E402
                             load_signal_noise, run_batch, with_k_edges)

TAG = "dir_softfilter_s0"
MODEL_DIR = "/home/levos/experiments/2026-10-21_soft_filter_direction"
R0_NPZ = "/home/levos/experiments/2026-10-24_track_point/r0_val.npz"
NORM_T, NORM_XYZ = 1385.5889, np.array([40.128475, 39.014675, 154.53514])
C, N_G = 0.299792458, 1.37
K = float(np.sqrt(N_G ** 2 - 1))
dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def fit_point(r, t, n):
    """Поперечное положение прямой по временам хитов при заданном направлении n. Возвращает точку ⟂ n."""
    a = np.array([0.0, 0.0, 1.0])
    if abs(float(a @ n)) > 0.9:
        a = np.array([1.0, 0.0, 0.0])
    e1 = np.cross(n, a); e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    z, p = r @ n, np.stack([r @ e1, r @ e2], 1)

    def resid(q):
        rho = np.linalg.norm(p - q, axis=1)
        pr = (z + K * rho) / C
        return np.median(np.abs((t - t.mean()) - (pr - pr.mean())))

    q0 = p.mean(0)
    best = min(((resid(q0 + d), q0 + d) for d in (np.array([u, v]) for u in (-120., -40., 0., 40., 120.)
                                                  for v in (-120., -40., 0., 40., 120.))), key=lambda e: e[0])
    out = minimize(lambda q: resid(np.asarray(q)), best[1], method="Nelder-Mead",
                   options=dict(maxiter=600, xatol=0.3, fatol=0.02))
    q = np.asarray(out.x)
    return q[0] * e1 + q[1] * e2


def line_dist(p1, n1, p2, n2):
    """Наименьшее расстояние между прямыми (метры); для почти параллельных — точка до прямой."""
    cr = np.cross(n1, n2)
    nc = np.linalg.norm(cr)
    dp = p1 - p2
    if nc > 1e-3:
        return abs(float(dp @ cr)) / nc
    return float(np.linalg.norm(np.cross(dp, n2)) / np.linalg.norm(n2))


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
    print(f"событий {N_EV}, в кате {cut.sum()}", flush=True)

    lab = np.load(R0_NPZ)
    r0_true = lab["r0"][np.array([int(d.eid) for d in ev])]

    # --- проход сетью: предсказанное направление и хиты, оставленные фильтром
    st = torch.load(STATS_PATH, weights_only=True)
    means, stds = st["means"].to(dev), st["stds"].to(dev)
    import re
    hdr = open(f"{MODEL_DIR}/train_{TAG}.log", encoding="utf-8").readline()
    g = lambda k, d="": (re.search(rf"{k}=(\S+)", hdr) or [None, d])[1]  # noqa: E731
    m = DirLoopedMPNN(int(g("layers")), int(g("loops")), in_ch=25 if g("centered") == "True" else 21,
                      aux_hit=float(g("aux_hit", "0")) > 0, nll=g("nll") == "True", fc=g("fc", "last"),
                      fc_period=int(g("fc_period", "0")), phys_edges=g("phys_edges") == "True").to(dev)
    m.load_state_dict(torch.load(f"{MODEL_DIR}/checkpoints/best_{TAG}.pt", map_location=dev))
    m.eval()
    fm = load_signal_noise(g("filter"), dev)
    thr = float(g("filter_thr", "0.5"))

    n_pred = np.full((N_EV, 3), np.nan)
    kept = [None] * N_EV
    with torch.no_grad():
        for b in DataLoader(ev, batch_size=32, shuffle=False):
            fb, _ = filter_batch(fm, b.clone(), dev, means, stds, thr)
            if fb is None:
                continue
            for d in fb.to_data_list():          # хиты после фильтра — вход сети
                kept[int(d.idx)] = d.x.numpy().astype(np.float64)
            _, res = run_batch(m, fb, dev, means, stds, centered=g("centered") == "True")
            o = (res[0] if isinstance(res, tuple) else res)[-1]
            n_pred[fb.idx.cpu().numpy()] = F.normalize(o[:, :3], dim=1).cpu().numpy()
    print("сеть прошла", flush=True)

    rows = {k: [] for k in ("A", "B", "C", "C'")}
    ang = []
    saved = []      # на каждое событие: подогнанная прямая, истинная прямая и где лежат хиты вдоль трека
    for i in np.where(cut)[0]:
        if np.isnan(r0_true[i, 0]):
            continue
        d = ev[i]
        nt = d.n.view(3).numpy().astype(np.float64); nt /= np.linalg.norm(nt)
        x_true = d.x.numpy().astype(np.float64)[d.y.numpy() == 1]
        try:
            pA = fit_point(x_true[:, 2:5] * NORM_XYZ, x_true[:, 1] * NORM_T, nt)
            rows["A"].append(line_dist(pA, nt, r0_true[i].astype(np.float64), nt))
        except Exception:
            pass
        xk = kept[i]
        if xk is None or len(xk) < 6:
            continue
        rk, tk = xk[:, 2:5] * NORM_XYZ, xk[:, 1] * NORM_T
        try:
            pB = fit_point(rk, tk, nt)
            rows["B"].append(line_dist(pB, nt, r0_true[i].astype(np.float64), nt))
        except Exception:
            pass
        np_i = n_pred[i]
        if np.isnan(np_i[0]):
            continue
        ang.append(np.degrees(np.arccos(np.clip(np_i @ nt, -1, 1))))
        try:
            pC = fit_point(rk, tk, np_i)
            rt = r0_true[i].astype(np.float64)
            rows["C"].append(line_dist(pC, np_i, rt, nt))
            # то же положение, но промах до истинной прямой: скос прямых метрику не смягчает
            rows["C'"].append(float(np.linalg.norm(np.cross(pC - rt, nt)) / np.linalg.norm(nt)))
            s_hits = (rk - rt) @ nt            # положение хитов вдоль истинного трека, м
            saved.append(np.concatenate([pC, np_i, rt, nt, [s_hits.min(), s_hits.max()]]))
        except Exception:
            pass

    имп = np.linalg.norm(np.cross(r0_true[cut & ~np.isnan(r0_true[:, 0])],
                                  np.stack([ev[i].n.view(3).numpy()
                                            for i in np.where(cut & ~np.isnan(r0_true[:, 0]))[0]])), axis=1)
    print(f"\nтривиальный ответ «прямая через центр кластера»: медиана {np.median(имп):.0f} м")
    print(f"угловая ошибка сети на этих событиях: медиана {np.median(ang):.2f}°")
    names = {"A": "A.  истинное направление + истинные сигнальные хиты",
             "B": "B.  истинное направление + хиты после фильтра",
             "C": "C.  направление от сети + хиты после фильтра",
             "C'": "C'. то же, но промах до истинной прямой (без скидки за скос)"}
    for k in ("A", "B", "C", "C'"):
        v = np.array(rows[k])
        v = v[np.isfinite(v)]
        print(f"{names[k]}: событий {len(v)}, медиана {np.median(v):6.1f} м, "
              f"68 % {np.percentile(v, 68):5.0f} м, 90 % {np.percentile(v, 90):5.0f} м")
    np.save("/home/levos/experiments/2026-10-25_point_baseline/lines_C.npy", np.array(saved))
    print(f"\nсохранено прямых для разбора: {len(saved)}")
    print("сеть с вторым членом потери (вес 0.3), для сравнения: 50.4 м")


if __name__ == "__main__":
    main()
