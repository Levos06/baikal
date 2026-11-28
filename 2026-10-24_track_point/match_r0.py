"""Шаг 1 к второму члену потери: достать точку трека r0 и проверить сшивку по временам хитов.

Иван Вячеславович 23.10: трек задаётся направлением и точкой, потеря должна сравнивать прямые, а не векторы
на сфере. Точки в наших шардах нет: при нормировке ветку `muons_prty` не перенесли (`do_pull_mus: False`).
Она есть в исходном файле: `muons_prty/individ` — 7 колонок на событие (θ, φ, x, y, z, энергия, время),
причём (x, y, z) — точка наибольшего сближения трека с началом координат (проверено 22.10: |r0·n| ≈ 3e-4).

Здесь: (1) сшиваем события val по `ev_ids` вида «тип_часть_номер», (2) проверяем сшивку физикой — по
(r0, n) предсказываем времена сигнальных хитов и сравниваем с данными. Времена в наших данных центрированы
по событию (среднее по всем хитам = 0), поэтому сравниваются не абсолютные времена, а отклонения от среднего
по сигнальным хитам. Координаты хитов центрированы по кластеру, r0 — в общей системе, поэтому перебираем все
три центра кластеров и смотрим, какой даёт малую невязку.
Запуск: python3 match_r0.py [N_СОБЫТИЙ]
"""
import sys

import h5py
import numpy as np

N_EV = int(sys.argv[1]) if len(sys.argv) > 1 else 300
NORMED = "/home3/ivkhar/Baikal/data/normed/baikal_mc2020_multi_split_0924mid_eq_norm.h5"
SOURCE = "/home3/ivkhar/Baikal/data/h5s/baikal_mc2020_multi_split_0924.h5"
NORM_T, NORM_XYZ = 1385.5889, np.array([40.128475, 39.014675, 154.53514])
C = 0.299792458          # м/нс
N_G = 1.37
K = float(np.sqrt(N_G ** 2 - 1))


def arr(node):
    return node["data"] if isinstance(node, h5py.Group) and "data" in node else node


def main():
    nf = h5py.File(NORMED, "r")
    g = nf["val"]
    ids = np.array([x.decode() for x in arr(g["ev_ids"])])
    starts = arr(g["ev_starts"])[:]
    data = arr(g["data"])
    labels = arr(g["labels"])

    keep = np.array([i.startswith(("nuatm_", "nue2_")) for i in ids])
    idx = np.where(keep)[0][:N_EV]
    print(f"нейтринных событий в val: {keep.sum()}, берём {len(idx)}")

    need = {}
    for i in idx:
        typ, part, num = ids[i].split("_")
        need.setdefault((typ, f"part_{part}"), []).append((i, int(num)))
    print("частей исходника:", {k: len(v) for k, v in need.items()})

    sf = h5py.File(SOURCE, "r")
    centers = arr(sf["nuatm"]["clusters_centers"])[:]
    print("центры кластеров:\n", np.round(centers, 1))

    rows = []
    for (typ, part), items in need.items():
        sid = np.array([x.decode() for x in arr(sf[typ]["ev_ids"][part])])
        pos = {s: j for j, s in enumerate(sid)}
        ind = arr(sf[typ]["muons_prty"]["individ"][part])[:]
        for i, num in items:
            key = f"{typ}_{part.split('_')[1]}_{num}"
            j = pos.get(key)
            if j is None:
                continue
            th, ph, x0, y0, z0, en, t0 = ind[j]
            rows.append((i, typ, np.array([x0, y0, z0]), float(t0),
                         np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])))
    print(f"сшито событий: {len(rows)}")

    # проверка: предсказанные времена сигнальных хитов против реальных
    for ci in range(len(centers) + 1):
        shift = np.zeros(3) if ci == len(centers) else centers[ci]
        res_all, used = [], 0
        for i, typ, r0, t0, n in rows:
            a, b = int(starts[i]), int(starts[i + 1])
            lab = labels[a:b]
            sig = lab != 0
            if sig.sum() < 3:
                continue
            x = data[a:b][sig]
            t = x[:, 1] * NORM_T
            r = x[:, 2:5] * NORM_XYZ + shift          # к общей системе
            d = r - r0
            z = d @ n
            rho = np.sqrt(np.maximum((d ** 2).sum(1) - z ** 2, 0))
            pred = (z + K * rho) / C
            res = (t - t.mean()) - (pred - pred.mean())   # времена центрированы по событию
            res_all.append(res); used += 1
        res_all = np.concatenate(res_all)
        nm = "без сдвига" if ci == len(centers) else f"центр {ci}: {np.round(shift, 1)}"
        print(f"  {nm:34s} событий {used:4d}  невязка: медиана |res| {np.median(np.abs(res_all)):8.1f} нс, "
              f"68 % {np.quantile(np.abs(res_all), 0.68):8.1f} нс")


if __name__ == "__main__":
    main()
