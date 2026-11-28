#!/usr/bin/env python3
"""Поперечный промах точки трека по сохранённым весам 2026-10-28_r0_fixed.

Зачем отдельный счёт: в прогонах 28.10 промах входит в потерю, но отдельной метрикой в лог не выводится,
поэтому ветку критерия «промах лучше 8 м» по логу проверить нельзя. Здесь он считается ровно той же
формулой, что в потере (расстояние между предсказанной и истинной прямыми, `line_distance`), на
фиксированной выборке val после того же фильтра сигнал/шум.

Вызов: python3 miss.py --ckpt <путь> [--val-size 16000] [--device cuda:0]
Код закрытого прогона не правится: модуль импортируется только для чтения.
"""
import argparse
import sys

import numpy as np
import torch
from torch_geometric.loader import DataLoader

sys.path.insert(0, "/home/levos/experiments/2026-10-28_r0_fixed")
from train_dir_r0_fix import (DirLoopedMPNN, R0_SCALE, angle_rad,  # noqa: E402
                              filter_batch, fixed_val_set, line_distance,
                              load_r0, load_signal_noise, run_batch)
from train_loop import STATS_PATH  # noqa: E402


def q(x, p):
    return float(np.percentile(x, p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--val-size", type=int, default=16000)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--filter", default="fclast_L2_N3")
    ap.add_argument("--filter-thr", type=float, default=0.5)
    a = ap.parse_args()

    device = torch.device(a.device)
    stats = torch.load(STATS_PATH, weights_only=True)
    means, stds = stats["means"].to(device), stats["stds"].to(device)

    # архитектура — ровно та, что в прогонах 28.10 (см. шапку их лога)
    model = DirLoopedMPNN(2, 3, grad_ckpt=False, keep_input=False, in_ch=25, aux_hit=True,
                          nll=True, fc="last", fc_period=0, phys_edges=True,
                          predict_r0=True).to(device)
    model.load_state_dict(torch.load(a.ckpt, map_location="cpu"), strict=True)
    model.eval()

    fmodel = load_signal_noise(a.filter, device)
    val_events = fixed_val_set(a.val_size)
    kept, st = [], [0, 0, 0]
    for b in DataLoader(val_events, batch_size=a.batch, shuffle=False):
        fb, s_ = filter_batch(fmodel, b, device, means, stds, a.filter_thr)
        st = [x + y for x, y in zip(st, s_)]
        if fb is not None:
            kept.extend(fb.to_data_list())
    print(f"фильтр {a.filter} p>{a.filter_thr}: оставлено {len(kept)}/{len(val_events)}, "
          f"сигнала сохранено {st[0] / st[1]:.3f}, чистота {st[0] / max(st[2], 1):.3f}", flush=True)

    r0 = load_r0("val")
    angs, miss, no_label = [], [], 0
    with torch.no_grad():
        for batch in DataLoader(kept, batch_size=a.batch, shuffle=False):
            batch, res = run_batch(model, batch, device, means, stds, True)
            outs = res[0] if isinstance(res, tuple) else res
            o = outs[-1]
            angs.append(torch.rad2deg(angle_rad(o[:, :3], batch.n)).cpu().numpy())
            tgt = r0[batch.eid.cpu()].to(o.device)
            good = ~torch.isnan(tgt[:, 0])
            no_label += int((~good).sum())
            if good.any():
                nd = torch.nn.functional.normalize(o[:, :3], dim=1)
                raw = o[:, -3:] * R0_SCALE
                p = raw - (raw * nd).sum(1, keepdim=True) * nd
                d = line_distance(p[good].double(), nd[good].double(),
                                  tgt[good].double(), batch.n[good].double())
                miss.append(d.cpu().numpy())
    angs = np.concatenate(angs)
    miss = np.concatenate(miss) if miss else np.array([np.nan])
    print(f"событий с ответом {len(angs)}, из них без метки точки {no_label}")
    print(f"угол°:  медиана {q(angs, 50):.3f}  68% {q(angs, 68):.3f}  90% {q(angs, 90):.3f}")
    print(f"промах м: медиана {q(miss, 50):.2f}  68% {q(miss, 68):.2f}  90% {q(miss, 90):.2f}  "
          f"среднее {float(np.mean(miss)):.2f}")


if __name__ == "__main__":
    main()
