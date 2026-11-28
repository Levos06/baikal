"""Шаг 1 эксперимента (NOTES.md): есть ли информация в направленном причинном графе.

Условие пары хитов для трека с направлением n (вывод — в NOTES.md), всё в физических единицах:
    | c·Δt − n·Δr | ≤ √(n_g² − 1)·|Δr_⊥| + c·σ_t
Считаются четыре вещи, по типам событий и внутри/вне ката Ивана Вячеславовича:
  1) доля выполняющих пар при истинном n: сигнал-сигнал, сигнал-шум, шум-шум;
  2) скан по сетке направлений (Фибоначчи): угол между argmax S(n) (число связей) и argmax λ(n) (число Перрона)
     и истинным направлением;
  3) S и λ как функция отклонения от истины — на каком угле падают до фона;
  4) причинная степень хита как разделитель сигнал/шум (P@R0.95 по хитам) при истинном n и при отклонениях,
     рядом — ненаправленный конус |Δt| ≤ d/c_воды (признак v2).
Запуск: python3 causal_check.py N_СОБЫТИЙ [N_НАПРАВЛЕНИЙ]
"""
import glob
import sys

import numpy as np
import torch

N_EV = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
N_DIR = int(sys.argv[2]) if len(sys.argv) > 2 else 1024

C = 0.299792458                      # м/нс, скорость света в вакууме
N_G = 1.37                           # групповой показатель преломления воды (AUDIT_FEATURES.md)
K = float(np.sqrt(N_G ** 2 - 1))     # 0.9364
C_W = C / N_G                        # групповая скорость, 0.2189 м/нс
SIG_T = 5.0                          # нс, допуск на разброс времён
NORM = (1385.5889, 40.128475, 39.014675, 154.53514)   # t, x, y, z — norm_param исходного h5
DATA = "/home/levos/experiments/data_direction_nu/val"
dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def fib_sphere(n):
    """Равномерная сетка направлений (спираль Фибоначчи)."""
    i = np.arange(n) + 0.5
    cz = 1 - 2 * i / n
    r = np.sqrt(np.maximum(0.0, 1 - cz ** 2))
    ph = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([r * np.cos(ph), r * np.sin(ph), cz], 1).astype(np.float32)


def perron(A, iters=30):
    """Собственное число Перрона (степенной метод) для пачки симметричных матриц A: (G, M, M)."""
    v = torch.full(A.shape[:2] + (1,), 1.0 / A.shape[1] ** 0.5, device=A.device)
    lam = torch.zeros(A.shape[0], device=A.device)
    for _ in range(iters):
        w = A @ v
        lam = w.norm(dim=1).squeeze(1)
        v = w / (lam[:, None, None] + 1e-12)
    return lam


def p_at_r(score, y, r=0.95):
    """Точность на полноте r по хитам (как Curve в главе петель, но без веса событий)."""
    o = np.argsort(-score)
    y = y[o]
    tp = np.cumsum(y)
    rec = tp / max(1, y.sum())
    prec = tp / np.arange(1, len(y) + 1)
    k = np.searchsorted(rec, r)
    return float(prec[k:].max()) if k < len(prec) else float("nan")


def main():
    shards = sorted(glob.glob(f"{DATA}/*.pt"))          # типы лежат по шардам: берём из каждого поровну
    per = max(1, N_EV // len(shards) + 1)
    ev = []
    for p in shards:
        ev.extend(torch.load(p, weights_only=False)[:per])
    ev = ev[:N_EV]
    grid = torch.from_numpy(fib_sphere(N_DIR)).to(dev)
    offs = [0, 1, 2, 5, 10, 15, 20, 30, 45, 90]          # отклонения от истины, градусы
    acc = {k: [] for k in ("ss", "sn", "nn", "ang_S", "ang_L", "typ", "cut", "nsig")}
    acc.update({f"S{o}": [] for o in offs})
    acc.update({f"L{o}": [] for o in offs})
    deg = {o: [] for o in offs}
    deg_cone, hit_y, hit_typ = [], [], []
    rng = np.random.default_rng(0)

    for e in ev:
        x = e.x.numpy().astype(np.float64)
        t = torch.tensor(x[:, 1] * NORM[0], dtype=torch.float32, device=dev)
        r = torch.tensor(x[:, 2:5] * np.array(NORM[1:]), dtype=torch.float32, device=dev)
        y = e.y.numpy().astype(np.int64)
        n_true = e.n.view(3).to(dev).float()
        n_true = n_true / n_true.norm()
        M = len(y)
        if M < 3:
            continue
        dt = t[None, :] - t[:, None]                      # (M, M)
        dr = r[None, :, :] - r[:, None, :]                # (M, M, 3)
        d2 = (dr ** 2).sum(-1)
        iu = torch.triu_indices(M, M, offset=1, device=dev)

        def adj(nv):                                      # (G, 3) -> (G, M, M) булева матрица
            proj = dr @ nv.T                              # (M, M, G)
            proj = proj.permute(2, 0, 1)
            perp2 = (d2[None] - proj ** 2).clamp(min=0)
            return (((C * dt[None] - proj).abs()) <= K * perp2.sqrt() + C * SIG_T)

        # 1) при истинном направлении
        A0 = adj(n_true[None])[0]
        ss = y[:, None] * y[None, :]
        pair_y = (ss[iu[0].cpu().numpy(), iu[1].cpu().numpy()])
        yi, yj = y[iu[0].cpu().numpy()], y[iu[1].cpu().numpy()]
        a = A0[iu[0], iu[1]].cpu().numpy()
        for key, msk in (("ss", (yi == 1) & (yj == 1)), ("sn", (yi + yj) == 1), ("nn", (yi == 0) & (yj == 0))):
            if msk.sum():
                acc[key].append(a[msk].mean())
            else:
                acc[key].append(np.nan)

        # 2) скан по сетке
        Ag = adj(grid).float()
        S = Ag.sum((1, 2))
        L = perron(Ag)
        for nm, v in (("S", S), ("L", L)):
            best = grid[int(v.argmax())]
            acc[f"ang_{nm}"].append(float(torch.rad2deg(torch.arccos((best * n_true).sum().clamp(-1, 1)))))

        # 3) S и λ при заданном отклонении (случайное направление на конусе вокруг истины)
        b = torch.randn(3, device=dev); b = b - (b * n_true).sum() * n_true; b = b / b.norm()
        offv = torch.stack([n_true * np.cos(np.deg2rad(o)) + b * np.sin(np.deg2rad(o)) for o in offs])
        Ao = adj(offv).float()
        So, Lo = Ao.sum((1, 2)), perron(Ao)
        nrm = M * (M - 1)
        for i, o in enumerate(offs):
            acc[f"S{o}"].append(float(So[i]) / nrm)
            acc[f"L{o}"].append(float(Lo[i]) / M)
            deg[o].append((Ao[i].sum(1) - Ao[i].diagonal()).cpu().numpy() / (M - 1))
        cone = ((dt.abs() <= d2.sqrt() / C_W + SIG_T).float().sum(1) - 1) / (M - 1)
        deg_cone.append(cone.cpu().numpy())
        hit_y.append(y); hit_typ.append(np.full(M, int(e.typ)))
        acc["typ"].append(int(e.typ)); acc["nsig"].append(int(y.sum()))
        strings = np.round(x[:, 2] / 0.03).astype(int) * 1000 + np.round(x[:, 3] / 0.03).astype(int)
        acc["cut"].append(int(y.sum() > 8 and len(np.unique(strings[y == 1])) >= 2))
        del Ag, Ao, A0

    typ = np.array(acc["typ"]); cut = np.array(acc["cut"], bool)
    print(f"событий {len(typ)}; nuatm {int((typ == 0).sum())}, nue2 {int((typ == 1).sum())}; в кате {cut.mean():.1%}",
          flush=True)
    print(f"\n1) доля пар, выполняющих условие при истинном n (медиана по событиям), допуск {SIG_T:.0f} нс:")
    print("  выборка            сигнал-сигнал  сигнал-шум  шум-шум")
    for nm, m in (("nuatm", typ == 0), ("nuatm в кате", (typ == 0) & cut), ("nue2", typ == 1),
                  ("nue2 в кате", (typ == 1) & cut)):
        v = [np.nanmedian(np.array(acc[k])[m]) for k in ("ss", "sn", "nn")]
        print(f"  {nm:18s} {v[0]:12.3f} {v[1]:11.3f} {v[2]:8.3f}")

    print("\n2) скан по сетке направлений: угол между максимумом и истиной (медиана, градусы)")
    print("  выборка            число связей S  число Перрона λ")
    for nm, m in (("nuatm", typ == 0), ("nuatm в кате", (typ == 0) & cut), ("nue2", typ == 1),
                  ("nue2 в кате", (typ == 1) & cut)):
        print(f"  {nm:18s} {np.median(np.array(acc['ang_S'])[m]):14.1f} {np.median(np.array(acc['ang_L'])[m]):16.1f}")

    print("\n3) S (доля выполняющих пар) и λ/M при отклонении от истины, медиана по событиям")
    print("  выборка           " + "".join(f"{o:>7}°" for o in offs))
    for nm, m in (("nuatm в кате S", (typ == 0) & cut), ("nuatm в кате λ", (typ == 0) & cut),
                  ("nuatm все S", typ == 0), ("nue2 в кате S", (typ == 1) & cut)):
        k = "L" if nm.endswith("λ") else "S"
        print(f"  {nm:18s}" + "".join(f"{np.median(np.array(acc[k + str(o)])[m]):8.3f}" for o in offs))

    hy, ht = np.concatenate(hit_y), np.concatenate(hit_typ)
    print("\n4) причинная степень хита как разделитель сигнал/шум, P@R0.95 по хитам")
    print("  тип     " + "".join(f"{o:>7}°" for o in offs) + "   конус без направления")
    for nm, m in (("nuatm", ht == 0), ("nue2", ht == 1)):
        row = "".join(f"{p_at_r(np.concatenate(deg[o])[m], hy[m]):8.3f}" for o in offs)
        print(f"  {nm:8s}" + row + f"{p_at_r(np.concatenate(deg_cone)[m], hy[m]):12.3f}")


if __name__ == "__main__":
    main()
