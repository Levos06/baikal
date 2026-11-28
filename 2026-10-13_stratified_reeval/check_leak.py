"""Проверка 2: были ли события test-выборки (и старого val) в шардах обучения.

Отпечаток события — blake2b от байтов его признаков x (хиты уже отсортированы по времени и в
выборке, и в шардах обучения — рецепт сверен побитово). Перебираются все 374 шарда обучения.
"""
import glob
import hashlib
from multiprocessing import Pool

import torch

TRAIN = sorted(glob.glob("/home/levos/experiments/data_processed_50k/train/*.pt"))


def fp(x):
    return hashlib.blake2b(x.contiguous().numpy().tobytes(), digest_size=16).hexdigest()


def load_set(paths):
    s = {}
    for p in paths:
        for d in torch.load(p, weights_only=False):
            s[fp(d.x)] = int(d.typ) if hasattr(d, "typ") else -1
    return s


def scan(path):
    return [fp(d.x) for d in torch.load(path, weights_only=False)]


if __name__ == "__main__":
    test = load_set(sorted(glob.glob("/home/levos/experiments/data_test_strat/test/*.pt")))
    oldval = load_set(sorted(glob.glob("/home/levos/experiments/data_processed_50k/val/*.pt")))
    print(f"test-выборка: {len(test)} уникальных отпечатков; старый val: {len(oldval)}", flush=True)
    hits_test, hits_val, n_train = {0: 0, 1: 0, 2: 0}, 0, 0
    with Pool(4) as pool:
        for k, fps in enumerate(pool.imap_unordered(scan, TRAIN)):
            n_train += len(fps)
            for h in fps:
                if h in test:
                    hits_test[test[h]] += 1
                if h in oldval:
                    hits_val += 1
            if k % 50 == 0:
                print(f"  шардов {k + 1}/{len(TRAIN)}", flush=True)
    print(f"событий обучения просмотрено: {n_train}")
    print(f"совпадений test-выборки с обучением по типам (0=muatm, 1=nuatm, 2=nue2): {hits_test}")
    print(f"совпадений старого val с обучением: {hits_val}")
