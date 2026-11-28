#!/usr/bin/env python3
"""Нарезка шардов по кату ПО ПРЕДСКАЗАНИЮ СЕТИ сигнал/шум, набор признаков v2.3.

Зачем. Иван Вячеславович 23.10 потребовал, чтобы кат 8:2 накладывался и при обучении, и считался по
предсказаниям сети, а не по разметке. Это было сделано на лету (`2026-10-25_cut_fair`, 2.5°), но стоило
дорого: чтобы набрать батч из 48 событий ката, загрузчик читает около 288 событий и пять шестых
выбрасывает — 66 с на эпоху вместо 27. Поэтому кат по сети нарезается один раз в шарды, ровно так же, как
29.10 был нарезан кат по истине (`2026-10-26_cut_shards`), и дальше вся серия идёт по обычной цене.

Правило ката — дословно из METHOD.md §2, но по вероятностям сети: больше 8 хитов с p > 0.5, и эти хиты не
меньше чем на двух гирляндах. Гирлянда опознаётся по паре (x, y), как везде в проекте.

События сохраняются ЦЕЛИКОМ, со всеми хитами: фильтр шума накладывается потом, в обучении, как и на
кат-шардах по истине. Истина (`d.y`) здесь используется только для контрольного сравнения двух катов и
никогда — для отбора.

Код закрытых прогонов не правится: модуль `train_dir_tv23` импортируется только для чтения.
Запуск: python3 make_cutnet_shards.py --split train [--limit N] [--device cuda:0]
"""
import argparse
import glob
import os
import sys

import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

SRC = "/home/levos/experiments/2026-10-29_transfer_v23"
sys.path.insert(0, SRC)
from train_dir_tv23 import (append_master_vertex, featurize,  # noqa: E402
                            load_signal_noise, with_k_edges)


def strings(xy):
    """Число разных гирлянд среди хитов — по паре (x, y), как в make_cut_shards.py."""
    return len({(round(a / 0.03), round(b / 0.03)) for a, b in xy.tolist()})


def passes_truth(d):
    """Кат по истинной разметке — только для контроля согласия, в отборе не участвует."""
    y = d.y == 1
    return int(y.sum()) > 8 and strings(d.x[y][:, 2:4]) >= 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--src", default="/home/levos/experiments/data_direction_nu")
    ap.add_argument("--out", default="/home/levos/experiments/data_direction_cutnet")
    ap.add_argument("--filter", default="fclast_L2_N3_v23_s1")
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--batch", type=int, default=256,
                    help="батч счёта; на угол не влияет, только на скорость нарезки")
    ap.add_argument("--limit", type=int, default=0, help="сколько шардов обработать (0 = все)")
    ap.add_argument("--offset", type=int, default=0,
                    help="с какого шарда начать: так работа делится между процессами без пересечений")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()

    device = torch.device(a.device)
    fmodel = load_signal_noise(a.filter, device)
    src_dir = f"{a.src}/{a.split}"
    out_dir = f"{a.out}/{a.split}"
    os.makedirs(out_dir, exist_ok=True)
    paths = sorted(glob.glob(f"{src_dir}/*.pt"))
    paths = paths[a.offset:]
    if a.limit:
        paths = paths[:a.limit]
    print(f"фильтр {a.filter} p>{a.thr} | шардов {len(paths)} | {src_dir} -> {out_dir}", flush=True)

    tot = kept = agree = kept_truth = 0
    for n, path in enumerate(paths, 1):
        events = torch.load(path, weights_only=False)
        # Рёбра в шардах не лежат: в обучении их строит with_k_edges при загрузке, и признаки v2.3
        # без них не считаются. Строим их на КОПИЯХ, чтобы сохранить события в том же виде, в каком
        # они лежат в исходных шардах и в кат-шардах по истине.
        prepped = [with_k_edges(d.clone()) for d in events]
        keep, pos = [], 0
        for batch in DataLoader(prepped, batch_size=a.batch, shuffle=False):
            with torch.no_grad():
                g = featurize(batch.clone().to(device))
                x_f, ei, bh, nr = append_master_vertex(g)
                p = F.softmax(fmodel(x_f, ei, nr, return_all=True, batch_hits=bh)[-1], dim=1)[:, 1].cpu()
            for i in range(batch.num_graphs):
                d = events[pos]            # исходное событие, без добавленных рёбер
                pos += 1
                k = p[batch.ptr[i]:batch.ptr[i + 1]] > a.thr
                ok = int(k.sum()) > 8 and strings(d.x[k][:, 2:4]) >= 2
                t_ok = passes_truth(d)
                kept_truth += int(t_ok)
                agree += int(ok == t_ok)
                if ok:
                    keep.append(d)
        assert pos == len(events), f"прошло {pos} событий из {len(events)}" 
        tot += len(events)
        kept += len(keep)
        if keep:
            torch.save(keep, f"{out_dir}/{os.path.basename(path)}")
        print(f"[{n}/{len(paths)}] {os.path.basename(path)}: всего {len(events)}, оставлено {len(keep)}; "
              f"накоплено {kept}/{tot} ({100 * kept / max(tot, 1):.1f} %), "
              f"катом по истине {kept_truth}, согласие {100 * agree / max(tot, 1):.2f} %", flush=True)

    print(f"\nИТОГО {a.split}: событий {tot}, оставлено катом по сети {kept} "
          f"({100 * kept / max(tot, 1):.2f} %), катом по истине {kept_truth}; "
          f"согласие двух катов {100 * agree / max(tot, 1):.2f} % событий", flush=True)

if __name__ == "__main__":
    main()
