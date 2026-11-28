"""Нейтринные шарды для реконструкции направления.

Источник — тот же нормированный h5, из которого собраны шарды сигнал/шум.
Рецепт признаков хита взят не по памяти, а сверен на 400 событиях val (13.10, с отрицательным
контролем «сдвиг на одно событие» → 0/100):
    x = строки data/data события, отсортированные по времени (колонка 1, устойчивая сортировка)
    y = (labels != 0) в том же порядке
Рёбра не храним: загрузчик строит временной граф k=4 сам по порядку хитов.

Отбор: только нейтрино (nuatm, nue2) — решение Ивана Вячеславовича 09–10.10, ШАЛы исключены.
Таргет: единичный вектор из prime_prty[:, 0:2] (θ°, φ°) — для нейтрино он побитово совпадает
с направлением трека в muons_prty/individ (проверено на 39 701 событии). Формула та же, что
в BaikalDatasetAngles: (sinθ cosφ, sinθ sin φ, cosθ).

Дополнительно на событие: энергия, вес fEventWeight (в первом прогоне не используется,
решение Льва 13.10), тип (0 = nuatm, 1 = nue2) и eid — номер события в сплите h5, чтобы любой
шард можно было сверить с источником. На хит — сырая метка lab (минус — трек, плюс — каскад).
"""
import os
import sys
import numpy as np
import h5py
import torch
from multiprocessing import Pool
from torch_geometric.data import Data

H5 = "/home3/ivkhar/Baikal/data/normed/baikal_mc2020_multi_split_0924mid_eq_norm.h5"
OUT = "/home/levos/experiments/data_direction_nu"
PER_SHARD = 20000
TYPES = {b"nuatm": 0, b"nue2": 1}


def unit_vectors(theta_deg, phi_deg):
    th = np.radians(theta_deg.astype(np.float64))
    ph = np.radians(phi_deg.astype(np.float64))
    n = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], axis=1)
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def build_shard(args):
    split, k, sel = args
    path = os.path.join(OUT, split, f"shard_{k:04d}.pt")
    if os.path.exists(path):
        return k, len(sel), "уже есть"
    with h5py.File(H5, "r") as f:
        g = f[split]
        es = g["ev_starts"]["data"]
        lo, hi = int(es[sel[0]]), int(es[sel[-1] + 1])
        data = g["data"]["data"][lo:hi]          # один сплошной кусок на шард
        labels = g["labels"]["data"][lo:hi]
        starts = es[sel[0]:sel[-1] + 2] - lo      # границы всех событий диапазона
        base = sel[0]
        pp = g["prime_prty"]["data"][sel[0]:sel[-1] + 1]
        ids = g["ev_ids"]["data"][sel[0]:sel[-1] + 1]
    out = []
    for i in sel:
        r = i - base
        a, b = int(starts[r]), int(starts[r + 1])
        x = data[a:b]
        o = np.argsort(x[:, 1], kind="stable")
        lab = labels[a:b][o]
        th, ph, en, _, _, w = pp[r]
        out.append(Data(
            x=torch.from_numpy(np.ascontiguousarray(x[o])),
            y=torch.from_numpy((lab != 0).astype(np.int64)),
            lab=torch.from_numpy(lab.astype(np.int32)),
            n=torch.from_numpy(unit_vectors(np.array([th]), np.array([ph]))),  # [1, 3] float64
            theta=torch.tensor([th], dtype=torch.float32),
            phi=torch.tensor([ph], dtype=torch.float32),
            energy=torch.tensor([en], dtype=torch.float32),
            weight=torch.tensor([w], dtype=torch.float32),
            typ=torch.tensor([TYPES[ids[r].split(b"_")[0]]], dtype=torch.long),
            eid=torch.tensor([i], dtype=torch.long),
        ))
    tmp = path + ".tmp"
    torch.save(out, tmp)
    os.replace(tmp, path)                          # недописанный шард не выглядит готовым
    return k, len(out), "собран"


def main(split, workers):
    os.makedirs(os.path.join(OUT, split), exist_ok=True)
    with h5py.File(H5, "r") as f:
        ids = f[split]["ev_ids"]["data"][:]
    typ = np.array([s.split(b"_")[0] for s in ids])
    sel = np.where((typ == b"nuatm") | (typ == b"nue2"))[0]
    print(f"{split}: событий {len(ids)}, нейтрино {len(sel)} "
          f"(nuatm {(typ == b'nuatm').sum()}, nue2 {(typ == b'nue2').sum()})", flush=True)
    jobs = [(split, k, sel[s:s + PER_SHARD]) for k, s in enumerate(range(0, len(sel), PER_SHARD))]
    done = 0
    with Pool(workers) as pool:
        for k, n, st in pool.imap_unordered(build_shard, jobs):
            done += n
            if k % 20 == 0 or k == len(jobs) - 1:
                print(f"  шард {k:04d}: {n} событий, {st}; всего {done}/{len(sel)}", flush=True)
    print(f"{split}: готово, {len(jobs)} шардов", flush=True)


if __name__ == "__main__":
    split = sys.argv[1]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    main(split, workers)
