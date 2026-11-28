"""Шаг 1б: почему максимум S(n) и λ(n) не на истинном направлении, и чинится ли это нормировкой.

`causal_check.py` показал: при истинном n условие выполняют 100 % сигнальных пар и 16 % шумовых, но argmax числа
связей S(n) лежит в ~75° от истины, и S даже растёт с отклонением. Причина геометрическая: полуширина разрешённой
полосы √(n_g²−1)·|Δr_⊥| зависит от n — для направлений, почти перпендикулярных Δr, полоса шире, и случайных пар
в неё попадает больше. Значит сравнивать надо не само S(n), а S(n) с его ожиданием при той же геометрии и
случайных временах.

Здесь считаются четыре оценки направления: argmax S, argmax λ (как было), argmax S/Ŝ и argmax λ/λ̂, где шляпка —
среднее по перестановкам времён хитов внутри события (геометрия та же, причинности нет). Каждая — на всех хитах
и отдельно на истинных сигнальных (оракул: предел того, что даст идеальный фильтр; у нас фильтр оставляет 87 %
чистоты при полноте 99.9 %).
Запуск: python3 causal_scan.py N_СОБЫТИЙ [N_НАПРАВЛЕНИЙ] [N_ПЕРЕСТАНОВОК]
"""
import glob
import sys

import numpy as np
import torch

N_EV = int(sys.argv[1]) if len(sys.argv) > 1 else 500
N_DIR = int(sys.argv[2]) if len(sys.argv) > 2 else 512
N_PERM = int(sys.argv[3]) if len(sys.argv) > 3 else 4

C = 0.299792458
N_G = 1.37
K = float(np.sqrt(N_G ** 2 - 1))
SIG_T = 5.0
NORM = (1385.5889, 40.128475, 39.014675, 154.53514)
DATA = "/home/levos/experiments/data_direction_nu/val"
dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
TYPES = {0: "nuatm", 1: "nue2"}


def fib_sphere(n):
    i = np.arange(n) + 0.5
    cz = 1 - 2 * i / n
    r = np.sqrt(np.maximum(0.0, 1 - cz ** 2))
    ph = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([r * np.cos(ph), r * np.sin(ph), cz], 1).astype(np.float32)


def perron(A, iters=30):
    v = torch.full(A.shape[:2] + (1,), 1.0 / A.shape[1] ** 0.5, device=A.device)
    lam = torch.zeros(A.shape[0], device=A.device)
    for _ in range(iters):
        w = A @ v
        lam = w.norm(dim=1).squeeze(1)
        v = w / (lam[:, None, None] + 1e-12)
    return lam


CHUNK = 512          # направлений за раз: память (G·M²) под мелкую сетку не влезает целиком


def scan(t, r, grid, gen):
    """S(n), λ(n) и их ожидания при случайных временах. Возвращает четыре вектора длины G."""
    M = len(t)
    dr = r[None, :, :] - r[:, None, :]
    d2 = (dr ** 2).sum(-1)
    eye = (1 - torch.eye(M, device=dev))[None]
    perms = [torch.randperm(M, generator=gen, device=dev) for _ in range(N_PERM)]
    out = []
    for g0 in range(0, grid.shape[0], CHUNK):
        gr = grid[g0:g0 + CHUNK]
        proj = (dr @ gr.T).permute(2, 0, 1)                    # (g, M, M)
        half = K * (d2[None] - proj ** 2).clamp(min=0).sqrt() + C * SIG_T

        def one(tt):
            dt = tt[None, :] - tt[:, None]
            A = ((C * dt[None] - proj).abs() <= half).float() * eye
            return A.sum((1, 2)), perron(A)

        S, L = one(t)
        Sh = torch.zeros_like(S); Lh = torch.zeros_like(L)
        for pm in perms:
            s, l = one(t[pm])
            Sh += s / N_PERM; Lh += l / N_PERM
        out.append((S, L, Sh, Lh))
        del proj, half
    return tuple(torch.cat([o[i] for o in out]) for i in range(4))


def main():
    shards = sorted(glob.glob(f"{DATA}/*.pt"))
    per = max(1, N_EV // len(shards) + 1)
    ev = []
    for p in shards:
        ev.extend(torch.load(p, weights_only=False)[:per])
    ev = ev[:N_EV]
    grid = torch.from_numpy(fib_sphere(N_DIR)).to(dev)
    gen = torch.Generator(device=dev); gen.manual_seed(0)
    keys = ["S", "L", "S/Ŝ", "λ/λ̂"]
    res = {(h, k): [] for h in ("все", "сигнал") for k in keys}
    typ, cut, nsig = [], [], []

    for e in ev:
        x = e.x.numpy().astype(np.float64)
        y = e.y.numpy().astype(np.int64)
        n_true = e.n.view(3).to(dev).float(); n_true = n_true / n_true.norm()
        strings = np.round(x[:, 2] / 0.03).astype(int) * 1000 + np.round(x[:, 3] / 0.03).astype(int)
        typ.append(int(e.typ)); nsig.append(int(y.sum()))
        cut.append(int(y.sum() > 8 and len(np.unique(strings[y == 1])) >= 2))
        for hits, name in ((np.ones(len(y), bool), "все"), (y == 1, "сигнал")):
            if hits.sum() < 3:
                for k in keys:
                    res[(name, k)].append(np.nan)
                continue
            t = torch.tensor(x[hits, 1] * NORM[0], dtype=torch.float32, device=dev)
            r = torch.tensor(x[hits, 2:5] * np.array(NORM[1:]), dtype=torch.float32, device=dev)
            S, L, Sh, Lh = scan(t, r, grid, gen)
            for k, v in zip(keys, (S, L, S / (Sh + 1e-9), L / (Lh + 1e-9))):
                best = grid[int(v.argmax())]
                res[(name, k)].append(float(torch.rad2deg(torch.arccos((best * n_true).sum().clamp(-1, 1)))))

    typ, cut = np.array(typ), np.array(cut, bool)
    print(f"событий {len(typ)}; nuatm {int((typ == 0).sum())}, nue2 {int((typ == 1).sum())}; в кате {cut.mean():.1%}; "
          f"сетка {N_DIR} направлений (~{np.degrees(np.sqrt(4 * np.pi / N_DIR)):.1f}° шаг), перестановок {N_PERM}")
    print("\nУгол между максимумом величины и истинным направлением, медиана по событиям (градусы).")
    print("Случайная оценка дала бы 90°; шаг сетки — предел снизу.")
    print(f"  {'выборка':22s}" + "".join(f"{('на ' + h + ', ' + k):>16s}" for h in ("все", "сигнал") for k in keys))
    for nm, m in (("nuatm", typ == 0), ("nuatm в кате", (typ == 0) & cut),
                  ("nue2", typ == 1), ("nue2 в кате", (typ == 1) & cut)):
        row = "".join(f"{np.nanmedian(np.array(res[(h, k)])[m]):16.1f}"
                      for h in ("все", "сигнал") for k in keys)
        print(f"  {nm:22s}" + row)


if __name__ == "__main__":
    main()
