"""Шаг 1в: направление причинным сканом, без сети направления — только фильтр сигнал/шум и геометрия.

`causal_scan.py` показал: число связей S(n) и число Перрона λ(n) указывают на истинное направление, если считать их
на сигнальных хитах, а на сырых (90 % шума) — нет. Фильтр у нас есть: сеть сигнал/шум `fclast_L2_N3`, порог 0.01
оставляет 99.9 % сигнала при чистоте 87 % (2026-10-21_soft_filter_direction). Здесь оценка направления строится так:
фильтр → причинный скан по оставленным хитам → argmax. Это небалуемая опора для главы: насколько далеко уедет
одна физика без обучения направлению (у сети сочетания — 2.5° в кате).

Скан трёхступенчатый: сетка Фибоначчи по всей сфере (грубо), потом два уточнения в шапке вокруг лучшего направления.
Выборка (4-й аргумент): all — как в данных; cut — только события ката; cutnuatm — кат и треки; nuatm — все треки.
Для сравнения с сетью нужен «cutnuatm»: причинный критерий выведен для трека, а кат в наших данных проходят
в основном каскады (nue2 13.3 % против nuatm 2.7 %), где направление из попарных времён не достаётся вовсе.
Запуск: python3 causal_direction.py N_СОБЫТИЙ [ПОРОГ] [N_НАПРАВЛЕНИЙ] [ВЫБОРКА]
"""
import glob
import sys

import numpy as np
import torch
import torch.nn.functional as F

N_EV = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
THR = float(sys.argv[2]) if len(sys.argv) > 2 else 0.01
N_DIR = int(sys.argv[3]) if len(sys.argv) > 3 else 4096
SEL = sys.argv[4] if len(sys.argv) > 4 else "all"      # all | cut | cutnuatm | nuatm
sys.argv = sys.argv[:1]

sys.path.insert(0, "/home/levos/experiments/2026-10-21_soft_filter_direction")
from train_direction import (STATS_PATH, add_features_21_norm, append_master_vertex,  # noqa: E402
                             load_signal_noise, with_k_edges)
from torch_geometric.loader import DataLoader  # noqa: E402

C = 0.299792458
N_G = 1.37
K = float(np.sqrt(N_G ** 2 - 1))
SIG_T = 5.0
NORM = (1385.5889, 40.128475, 39.014675, 154.53514)
DATA = "/home/levos/experiments/data_direction_nu/val"
CHUNK = 512
dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def fib_sphere(n):
    i = np.arange(n) + 0.5
    cz = 1 - 2 * i / n
    r = np.sqrt(np.maximum(0.0, 1 - cz ** 2))
    ph = np.pi * (1 + 5 ** 0.5) * i
    return torch.from_numpy(np.stack([r * np.cos(ph), r * np.sin(ph), cz], 1).astype(np.float32))


def cap(n0, deg, m):
    """m направлений в шапке радиуса deg вокруг n0 (спираль в локальных осях)."""
    a = torch.tensor([0.0, 0.0, 1.0], device=n0.device)
    if abs(float((a * n0).sum())) > 0.9:
        a = torch.tensor([1.0, 0.0, 0.0], device=n0.device)
    e1 = torch.cross(n0, a, dim=0); e1 = e1 / e1.norm()
    e2 = torch.cross(n0, e1, dim=0)
    i = torch.arange(m, device=n0.device, dtype=torch.float32) + 0.5
    th = torch.deg2rad(torch.tensor(float(deg), device=n0.device)) * (i / m).sqrt()
    ph = np.pi * (1 + 5 ** 0.5) * i
    v = (n0[None] * th.cos()[:, None] + (e1[None] * ph.cos()[:, None] + e2[None] * ph.sin()[:, None]) * th.sin()[:, None])
    return v / v.norm(dim=1, keepdim=True)


def best_dir(t, r, grid, n_perm=2):
    """argmax отношений S(n)/Ŝ(n) и λ(n)/λ̂(n), где шляпка — среднее по перестановкам времён (та же геометрия,
    причинности нет). Без нормировки максимум ложится мимо: полуширина полосы сама зависит от направления
    (см. NOTES.md и causal_scan.py)."""
    M = len(t)
    dr = r[None, :, :] - r[:, None, :]
    d2 = (dr ** 2).sum(-1)
    eye = (1 - torch.eye(M, device=dev))[None]
    g = torch.Generator(device=dev); g.manual_seed(M)
    perms = [torch.randperm(M, generator=g, device=dev) for _ in range(n_perm)]
    bS = bL = None; vS = vL = -1.0
    for g0 in range(0, grid.shape[0], CHUNK):
        gr = grid[g0:g0 + CHUNK]
        proj = (dr @ gr.T).permute(2, 0, 1)
        half = K * (d2[None] - proj ** 2).clamp(min=0).sqrt() + C * SIG_T

        def one(tt):
            dt = tt[None, :] - tt[:, None]
            A = ((C * dt[None] - proj).abs() <= half).float() * eye
            v = torch.full((A.shape[0], M, 1), M ** -0.5, device=dev)
            for _ in range(25):
                w = A @ v
                lam = w.norm(dim=1).squeeze(1)
                v = w / (lam[:, None, None] + 1e-12)
            return A.sum((1, 2)), lam

        S, L = one(t)
        Sh = torch.zeros_like(S); Lh = torch.zeros_like(L)
        for pm in perms:
            s_, l_ = one(t[pm])
            Sh += s_ / n_perm; Lh += l_ / n_perm
        rS, rL = S / (Sh + 1e-9), L / (Lh + 1e-9)
        if float(rS.max()) > vS:
            vS = float(rS.max()); bS = gr[int(rS.argmax())]
        if float(rL.max()) > vL:
            vL = float(rL.max()); bL = gr[int(rL.argmax())]
        del proj, half
    return bS, bL


def ang(a, b):
    return float(torch.rad2deg(torch.arccos((a * b).sum().clamp(-1, 1))))


def in_cut(e):
    x = e.x.numpy(); y = e.y.numpy()
    strings = np.round(x[:, 2] / 0.03).astype(int) * 1000 + np.round(x[:, 3] / 0.03).astype(int)
    return int(y.sum()) > 8 and len(np.unique(strings[y == 1])) >= 2


def pick(e):
    if SEL == "all":
        return True
    if SEL == "nuatm":
        return int(e.typ) == 0
    if SEL == "cut":
        return in_cut(e)
    return int(e.typ) == 0 and in_cut(e)


def main():
    shards = sorted(glob.glob(f"{DATA}/*.pt"))        # типы лежат по шардам: берём из каждого поровну,
    per = max(1, -(-N_EV // len(shards)))             # иначе в выборку попадают только nuatm из первых шардов
    ev = []
    for p in shards:
        got = [e for e in torch.load(p, weights_only=False) if pick(e)][:per]
        ev.extend(got)
        print(f"  {p.split('/')[-1]}: +{len(got)}, всего {len(ev)}", flush=True)
    ev = [with_k_edges(e) for e in ev[:N_EV]]
    st = torch.load(STATS_PATH, weights_only=True)
    means, stds = st["means"].to(dev), st["stds"].to(dev)
    fm = load_signal_noise("fclast_L2_N3", dev)
    grid = fib_sphere(N_DIR).to(dev)

    errS, errL, typ, cut, kept, pur = [], [], [], [], [], []
    with torch.no_grad():
        for b in DataLoader(ev, batch_size=32, shuffle=False):
            gb = add_features_21_norm(b.clone().to(dev), means, stds)
            x_f, ei, bh, nr = append_master_vertex(gb)
            pf = F.softmax(fm(x_f, ei, nr, return_all=True, batch_hits=bh)[-1], 1)[:, 1].cpu()
            for i, d in enumerate(b.to_data_list()):
                lo, hi = int(b.ptr[i]), int(b.ptr[i + 1])
                k = (pf[lo:hi] > THR).numpy()
                x = d.x.numpy().astype(np.float64)
                y = d.y.numpy().astype(np.int64)
                n_true = d.n.view(3).to(dev).float(); n_true = n_true / n_true.norm()
                strings = np.round(x[:, 2] / 0.03).astype(int) * 1000 + np.round(x[:, 3] / 0.03).astype(int)
                typ.append(int(d.typ))
                cut.append(int(y.sum() > 8 and len(np.unique(strings[y == 1])) >= 2))
                if k.sum() < 3:
                    errS.append(np.nan); errL.append(np.nan); kept.append(k.sum()); pur.append(np.nan)
                    continue
                kept.append(int(k.sum())); pur.append(float(y[k].mean()))
                t = torch.tensor(x[k, 1] * NORM[0], dtype=torch.float32, device=dev)
                r = torch.tensor(x[k, 2:5] * np.array(NORM[1:]), dtype=torch.float32, device=dev)
                bS, bL = best_dir(t, r, grid)
                for v0, out in ((bS, errS), (bL, errL)):
                    v = v0
                    for rad, m in ((5.0, 512), (1.0, 256)):       # уточнение в шапке
                        g = cap(v, rad, m)
                        s, l = best_dir(t, r, g)
                        v = s if out is errS else l
                    out.append(ang(v, n_true))

    typ, cut = np.array(typ), np.array(cut, bool)
    errS, errL, kept, pur = (np.array(a, dtype=float) for a in (errS, errL, kept, pur))
    print(f"событий {len(typ)}; nuatm {int((typ == 0).sum())}, nue2 {int((typ == 1).sum())}; в кате {cut.mean():.1%}; "
          f"порог {THR}; сетка {N_DIR} + уточнение 5°/1°")
    print(f"оставлено хитов: медиана {np.nanmedian(kept):.0f}, чистота оставленного {np.nanmedian(pur):.2f}; "
          f"без оценки (меньше 3 хитов) {np.mean(np.isnan(errS)):.1%}")
    print("\nУгловая ошибка направления, медиана (градусы). Сеть сочетания для сравнения: 2.5° в кате.")
    print(f"  {'выборка':22s}{'число связей S':>16s}{'число Перрона λ':>18s}")
    for nm, m in (("все", np.ones_like(cut)), ("в кате", cut), ("nuatm", typ == 0), ("nuatm в кате", (typ == 0) & cut),
                  ("nue2", typ == 1), ("nue2 в кате", (typ == 1) & cut)):
        print(f"  {nm:22s}{np.nanmedian(errS[m]):16.1f}{np.nanmedian(errL[m]):18.1f}")
    np.savez(f"/home/levos/experiments/2026-10-22_causal_graph/dir_scan_thr{THR}.npz",
             errS=errS, errL=errL, typ=typ, cut=cut, kept=kept, pur=pur)


if __name__ == "__main__":
    main()
