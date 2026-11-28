#!/usr/bin/env python3
"""Медиана ошибки по числу проходов петли у обученной сети направления на v2.3.

Зачем отдельный счёт: в `LoopedMPNN` ядро прогоняется `loops` раз общими весами, а голова одна на все
проходы, поэтому число проходов — ручка времени исполнения. Сеть, обученная на трёх проходах, может
быть прогнана на десяти без переобучения. Так проверяется пункт 21.6.3 (петли с переменным числом
проходов) без расхода карты.

Кроме медианы по проходам считается угол между ответами соседних проходов (сигнал остановки) и
медианная σ по проходам. Критерий и контроль — в NOTES.md.

Вызов: python3 loops.py --ckpt <путь> [--loops 10] [--device cuda:0]
Код закрытого прогона не правится: модуль импортируется только для чтения.
"""
import argparse
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

SRC = "/home/levos/experiments/2026-10-29_transfer_v23"
sys.path.insert(0, SRC)
import train_dir_tv23 as T  # noqa: E402
from train_dir_tv23 import (DirLoopedMPNN, angle_rad, filter_batch,  # noqa: E402
                            fixed_val_set, load_signal_noise, run_batch)
from train_sn_v23 import IN_DIM  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--loops", type=int, default=10)
    ap.add_argument("--val-size", type=int, default=4800)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--data-dir", default="/home/levos/experiments/data_direction_cut")
    ap.add_argument("--filter", default="fclast_L2_N3_v23_s1")
    ap.add_argument("--filter-thr", type=float, default=0.5)
    a = ap.parse_args()

    T.DATA_DIR = a.data_dir          # fixed_val_set читает глобальную переменную модуля
    device = torch.device(a.device)

    # архитектура — ровно та, что в шапке лога tv23_s0: L2xN3, centered, aux_hit, nll, fc=last.
    # loops здесь другой — это и есть измеряемая ручка; веса общие, форма state_dict от него не зависит.
    model = DirLoopedMPNN(2, a.loops, grad_ckpt=False, keep_input=False, in_ch=IN_DIM + 4,
                          aux_hit=True, nll=True, fc="last", fc_period=0).to(device)
    model.load_state_dict(torch.load(a.ckpt, map_location="cpu"), strict=True)
    model.eval()
    print(f"веса {a.ckpt} | проходов {a.loops} | параметров "
          f"{sum(p.numel() for p in model.parameters())}", flush=True)

    fmodel = load_signal_noise(a.filter, device)
    val_events = fixed_val_set(a.val_size)
    kept, st = [], [0, 0, 0]
    for b in DataLoader(val_events, batch_size=a.batch, shuffle=False):
        fb, s_ = filter_batch(fmodel, b, device, a.filter_thr)
        st = [x + y for x, y in zip(st, s_)]
        if fb is not None:
            kept.extend(fb.to_data_list())
    print(f"фильтр {a.filter} p>{a.filter_thr}: на val оставлено событий {len(kept)}/{len(val_events)}, "
          f"сигнала сохранено {st[0] / st[1]:.3f}, чистота {st[0] / max(st[2], 1):.3f}", flush=True)

    errs, step, sig = [[] for _ in range(a.loops)], [[] for _ in range(a.loops)], \
        [[] for _ in range(a.loops)]
    with torch.no_grad():
        for batch in DataLoader(kept, batch_size=a.batch, shuffle=False):
            batch, res = run_batch(model, batch, device, centered=True)
            outs = res[0] if isinstance(res, tuple) else res
            prev = None
            for k, o in enumerate(outs):
                errs[k].append(torch.rad2deg(angle_rad(o[:, :3], batch.n)).cpu().numpy())
                sig[k].append(torch.rad2deg(torch.exp(0.5 * o[:, 3])).cpu().numpy())
                if prev is not None:
                    d = angle_rad(o[:, :3], F.normalize(prev[:, :3].double(), dim=1))
                    step[k].append(torch.rad2deg(d).cpu().numpy())
                prev = o

    print("\nпроход | медиана° |   68 %° |  сдвиг от прошлого прохода° | медиана σ°")
    for k in range(a.loops):
        e = np.concatenate(errs[k])
        s = np.concatenate(sig[k])
        d = f"{np.median(np.concatenate(step[k])):>27.3f}" if step[k] else " " * 27
        print(f"{k + 1:>6} | {np.median(e):>8.3f} | {np.percentile(e, 68):>7.3f} |{d} | "
              f"{np.median(s):>9.3f}", flush=True)


if __name__ == "__main__":
    main()
