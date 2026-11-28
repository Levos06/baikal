"""Нарезает шарды только из событий ката 8:2 — чтобы прогоны на кате не читали лишнего.

Повод. Честный кат (`2026-10-25_cut_fair`) считался по 66 с на эпоху вместо обычных 27: чтобы набрать
батч из 48 событий ката, загрузчик читает примерно 288 событий и пять шестых выбрасывает. Лев 26.10
решил строить дальнейшие эксперименты как добавления к этой сети, значит прогонов на кате будет много,
и разовая нарезка окупается с первого же.

Кат — по истинной разметке: больше 8 сигнальных хитов не меньше чем на двух гирляндах; гирлянда
опознаётся по паре (x, y), как везде в проекте. Кат по истине равносилен кату по сети (совпадение 99.0 %,
`2026-10-25_cut_agreement`), а здесь он ещё и даром.

Поля событий сохраняются как есть, порядок внутри шарда сохраняется, нумерация шардов — своя сквозная.
Запуск: python3 make_cut_shards.py SPLIT [N_ПРОЦЕССОВ]
"""
import glob
import os
import sys
from multiprocessing import Pool

import numpy as np
import torch

SPLIT = sys.argv[1] if len(sys.argv) > 1 else "val"
NPROC = int(sys.argv[2]) if len(sys.argv) > 2 else 8
SRC = f"/home/levos/experiments/data_direction_nu/{SPLIT}"
OUT = f"/home/levos/experiments/data_direction_cut/{SPLIT}"


def passes(d):
    y = (d.y == 1).numpy()
    if y.sum() <= 8:
        return False
    xy = d.x[y][:, 2:4].tolist()
    return len({(round(a / 0.03), round(b / 0.03)) for a, b in xy}) >= 2


def do_shard(path):
    ev = torch.load(path, weights_only=False)
    keep = [d for d in ev if passes(d)]
    name = os.path.basename(path)
    if keep:
        torch.save(keep, f"{OUT}/{name}")
    return name, len(ev), len(keep)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    shards = sorted(glob.glob(f"{SRC}/*.pt"))
    print(f"{SPLIT}: шардов {len(shards)}, процессов {NPROC}", flush=True)
    tot = kept = 0
    with Pool(NPROC) as pool:
        for i, (nm, n, k) in enumerate(pool.imap_unordered(do_shard, shards)):
            tot += n
            kept += k
            if i % 25 == 0:
                print(f"  {i + 1}/{len(shards)}: всего {tot}, в кате {kept} ({kept / max(tot, 1):.1%})",
                      flush=True)
    print(f"готово: событий {tot}, оставлено {kept} ({kept / tot:.1%})")
    print(f"шардов на выходе: {len(glob.glob(OUT + '/*.pt'))}, каталог {OUT}")
