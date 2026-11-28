"""Метка r0 — НАСТОЯЩАЯ точка трека из Монте-Карло, переведённая в систему координат наших хитов.

Что где лежит (проверено 24.10):
- точка трека: `muons_prty/individ` исходного h5, колонки 2–4; она перпендикулярна направлению, то есть это
  точка наибольшего сближения трека с началом координат ОБЩЕЙ системы детектора (|r0·n| ~ 3e-4);
- координаты наших хитов центрированы по кластеру, номер кластера зашит в номер канала: `channels // 288`
  (постоянен внутри события — проверено на 2000 событиях);
- соответствие «номер кластера → строка `clusters_centers`» установлено перебором: номера совпадают.
  Для каждого кластера правильный центр даёт расхождение с независимой подгонкой 7–14 м, следующий по
  качеству — 140–220 м, то есть соответствие не угадано.

Отсюда метка: r0_наше = r0_individ − centers[channels // 288]. Сохраняются также направление (для сверки
перпендикулярности), номер кластера и расстояние от начала координат до прямой — прицельный параметр.
Запуск: python3 real_r0.py SPLIT
"""
import sys

import h5py
import numpy as np

SPLIT = sys.argv[1] if len(sys.argv) > 1 else "val"
NORMED = "/home3/ivkhar/Baikal/data/normed/baikal_mc2020_multi_split_0924mid_eq_norm.h5"
SOURCE = "/home3/ivkhar/Baikal/data/h5s/baikal_mc2020_multi_split_0924.h5"
OUT = f"/home/levos/experiments/2026-10-24_track_point/r0_{SPLIT}.npz"


def arr(node):
    return node["data"] if isinstance(node, h5py.Group) and "data" in node else node


def main():
    nf = h5py.File(NORMED, "r")
    g = nf[SPLIT]
    ids = np.array([x.decode() for x in arr(g["ev_ids"])])
    starts = arr(g["ev_starts"])[:]
    chan = arr(g["channels"])
    n_ev = len(ids)
    print(f"{SPLIT}: событий {n_ev}", flush=True)

    cluster = np.full(n_ev, -1, dtype=np.int16)
    step = 200000
    for a in range(0, n_ev, step):                      # номер кластера — по первому каналу события
        b = min(a + step, n_ev)
        lo, hi = int(starts[a]), int(starts[b])
        c = chan[lo:hi]
        cluster[a:b] = (c[starts[a:b] - lo] // 288).astype(np.int16)
    print("кластеры:", dict(zip(*np.unique(cluster, return_counts=True))), flush=True)

    sf = h5py.File(SOURCE, "r")
    centers = arr(sf["nuatm"]["clusters_centers"])[:]
    R0 = np.full((n_ev, 3), np.nan, dtype=np.float32)
    NDIR = np.full((n_ev, 3), np.nan, dtype=np.float32)

    need = {}
    for i, s in enumerate(ids):
        typ, part, num = s.split("_")
        if typ in ("nuatm", "nue2"):
            need.setdefault((typ, f"part_{part}"), []).append((i, int(num)))
    print("частей исходника:", {k: len(v) for k, v in need.items()}, flush=True)

    for (typ, part), items in need.items():
        sid = np.array([x.decode() for x in arr(sf[typ]["ev_ids"][part])])
        pos = {s: j for j, s in enumerate(sid)}
        ind = arr(sf[typ]["muons_prty"]["individ"][part])[:]
        miss = 0
        for i, num in items:
            j = pos.get(f"{typ}_{part.split('_')[1]}_{num}")
            if j is None:
                miss += 1
                continue
            th, ph, x0, y0, z0 = ind[j][:5]
            ci = int(cluster[i])
            if not (0 <= ci < len(centers)):
                miss += 1
                continue
            R0[i] = np.array([x0, y0, z0]) - centers[ci]       # в систему координат хитов
            NDIR[i] = [np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)]
        print(f"  {typ}/{part}: {len(items)} событий, не нашлось {miss}", flush=True)

    ok = ~np.isnan(R0[:, 0])
    imp = np.linalg.norm(np.cross(R0[ok], NDIR[ok]), axis=1)    # прицельный параметр к центру кластера
    perp = np.abs((R0[ok] * NDIR[ok]).sum(1)) / np.linalg.norm(R0[ok], axis=1).clip(1e-9)
    np.savez(OUT, r0=R0, n=NDIR, cluster=cluster, imp=np.where(ok, np.nan, np.nan))
    d = np.load(OUT)
    np.savez(OUT, r0=R0, n=NDIR, cluster=cluster)
    print(f"размечено {ok.sum()} из {n_ev} ({ok.mean():.1%})")
    print(f"  прицельный параметр к центру кластера: медиана {np.median(imp):.1f} м, "
          f"90 % {np.quantile(imp, 0.9):.0f} м")
    print(f"  проверка перпендикулярности |r0·n|/|r0| (до сдвига была ~3e-4): медиана {np.median(perp):.3f}")
    print(f"сохранено: {OUT}")


if __name__ == "__main__":
    main()
