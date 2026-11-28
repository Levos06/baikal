#!/usr/bin/env python3
"""Точность головы плотной подсказки по хитам: угадывает ли сеть s̃ и ρ относительно трека.

Зачем отдельный счёт: в логе прогона этих чисел нет, а по углу (1.509° против контроля 1.62–1.65°)
нельзя отличить «сеть выучила геометрию хита» от «вторая плотная задача на общих весах работает
регуляризатором». Для разговора 06.11 это два разных утверждения, см. NOTES.md.

Контроль раньше вывода: медианный угол на том же val должен воспроизвести 1.509° из лога.
Тривиальный предсказатель: s̃ → 0, ρ → медиана ρ по этим же хитам.

Вызов: python3 geom_quality.py --ckpt <путь> [--device cuda:0]
Код закрытого прогона не правится: модуль импортируется только для чтения.
"""
import argparse
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from torch_geometric.utils import scatter

SRC = "/home/levos/experiments/2026-10-29_hit_geom"
sys.path.insert(0, SRC)
import train_dir_hitgeom as T  # noqa: E402
from train_dir_hitgeom import (DirLoopedMPNN, angle_rad, filter_batch,  # noqa: E402
                               fixed_val_set, load_r0, load_signal_noise, run_batch,
                               NORM_STD, STATS_PATH)


def targets(batch, r0):
    """s̃ и ρ в метрах, ровно по формулам потери из закрытого кода (train_dir_hitgeom.py, 432-450)."""
    tgt = r0[batch.eid.cpu()].to(batch.x.device)
    ok = ~torch.isnan(tgt[:, 0])
    tgt = torch.nan_to_num(tgt, nan=0.0)
    m = (batch.y == 1) & ok[batch.batch]
    std = NORM_STD.to(batch.x.device)
    pos = (batch.x[:, 2:5] * std[1:4]).double()
    nh = F.normalize(batch.n.double(), dim=1)[batch.batch]
    dp = pos - tgt.double()[batch.batch]
    s = (dp * nh).sum(1)
    rho = (dp - s[:, None] * nh).norm(dim=1)
    w = m.double()
    cnt = scatter(w, batch.batch, dim=0, dim_size=batch.num_graphs, reduce="sum")
    sm = scatter(s * w, batch.batch, dim=0, dim_size=batch.num_graphs,
                 reduce="sum") / cnt.clamp_min(1.0)
    return torch.stack([s - sm[batch.batch], rho], dim=1), m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--val-size", type=int, default=4800)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--filter", default="fclast_L2_N3")
    ap.add_argument("--filter-thr", type=float, default=0.5)
    a = ap.parse_args()

    device = torch.device(a.device)
    stats = torch.load(STATS_PATH, weights_only=True)
    means, stds = stats["means"].to(device), stats["stds"].to(device)

    # архитектура — ровно из шапки лога hitgeom_w1.0_s0: L2xN3, centered (in_ch 25), aux_hit, nll,
    # phys_edges, fc=last, плюс голова геометрии. params должно выйти 2 201 352.
    model = DirLoopedMPNN(2, 3, grad_ckpt=False, keep_input=False, in_ch=25, aux_hit=True,
                          nll=True, fc="last", fc_period=0, phys_edges=True,
                          predict_r0=False, hit_geom=True).to(device)
    model.load_state_dict(torch.load(a.ckpt, map_location="cpu"), strict=True)
    model.eval()
    print(f"веса {a.ckpt} | параметров {sum(p.numel() for p in model.parameters())}", flush=True)

    r0 = load_r0("val")
    fmodel = load_signal_noise(a.filter, device)
    val_events = fixed_val_set(a.val_size)
    kept, st = [], [0, 0, 0]
    for b in DataLoader(val_events, batch_size=a.batch, shuffle=False):
        fb, s_ = filter_batch(fmodel, b, device, means, stds, a.filter_thr)
        st = [x + y for x, y in zip(st, s_)]
        if fb is not None:
            kept.extend(fb.to_data_list())
    print(f"фильтр {a.filter} p>{a.filter_thr}: на val оставлено событий {len(kept)}/{len(val_events)}, "
          f"сигнала сохранено {st[0] / st[1]:.3f}, чистота оставленного {st[0] / max(st[2], 1):.3f}",
          flush=True)

    ang, pred = [], [[] for _ in range(3)]
    tru, nhit, nev = [], 0, 0
    with torch.no_grad():
        for batch in DataLoader(kept, batch_size=a.batch, shuffle=False):
            batch, res = run_batch(model, batch, device, means, stds, centered=True)
            outs, hit_outs = res
            ang.append(torch.rad2deg(angle_rad(outs[-1][:, :3], batch.n)).cpu().numpy())
            tg, m = targets(batch, r0)
            if not m.any():
                continue
            tru.append(tg[m].cpu().numpy())
            for k, o in enumerate(hit_outs):
                pred[k].append((o[:, 2:4].double()[m] * 30.0).cpu().numpy())
            nhit += int(m.sum())
            nev += batch.num_graphs

    med_ang = float(np.median(np.concatenate(ang)))
    print(f"\nКОНТРОЛЬ: медианный угол на этом val {med_ang:.3f}° (в логе прогона 1.509°)", flush=True)
    tru = np.concatenate(tru)
    print(f"сигнальных хитов с меткой трека {nhit} в {nev} событиях; "
          f"метки: s̃ медиана |{np.median(np.abs(tru[:, 0])):.2f}| м, "
          f"ρ медиана {np.median(tru[:, 1]):.2f} м", flush=True)

    rho_const = float(np.median(tru[:, 1]))
    triv = np.stack([np.abs(tru[:, 0]), np.abs(tru[:, 1] - rho_const)], axis=1)
    print(f"\nтривиальный предсказатель: s̃ → 0, ρ → {rho_const:.2f} м (медиана по этим же хитам)")
    print(f"его медиана |ошибки|: s̃ {np.median(triv[:, 0]):.2f} м, ρ {np.median(triv[:, 1]):.2f} м")

    print("\nпроход | s̃: медиана |Δ| м | 68 % м |    r | отн. | "
          "ρ: медиана |Δ| м | 68 % м |    r | отн.")
    for k in range(3):
        p = np.concatenate(pred[k])
        d = np.abs(p - tru)
        row = f"{k + 1:>6} |"
        for j in (0, 1):
            med = np.median(d[:, j])
            r = float(np.corrcoef(p[:, j], tru[:, j])[0, 1])
            row += (f" {med:>16.2f} | {np.percentile(d[:, j], 68):>6.2f} | "
                    f"{r:>4.2f} | {np.median(triv[:, j]) / max(med, 1e-9):>4.2f} |")
        print(row, flush=True)


if __name__ == "__main__":
    main()
