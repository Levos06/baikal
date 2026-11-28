#!/usr/bin/env python3
"""Как сеть сигнал/шум отрабатывает на отдельных событиях (просьба Ивана Вячеславовича, 28.10).

Он просил «явно посмотреть, как отрабатывает сеть», а не ещё одну сводную метрику. Поэтому здесь —
отдельные события кат-набора val: каждый хит показан на двух проекциях, форма значка — правда
(кружок сигнал, крестик шум), цвет — вероятность сигнала по сети. Так видно не «точность 0.98»,
а в каком месте события сеть сомневается.

События не выбираются руками: берётся выборка val, по каждому событию считается число ошибок сети при
пороге 0.5, и показываются три случая — чистое, с ошибками и бедное хитами. Какие именно это оказались
события, печатается, чтобы картинку можно было повторить.

Вызов: python3 draw_examples.py [--events 400] [--thr 0.5] [--out <png>]
"""
import argparse
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/levos/experiments/2026-10-24_direction_v23")
sys.path.insert(0, "/home/levos/baikal_style")
from train_dir_v23 import (append_master_vertex, featurize,  # noqa: E402
                           load_signal_noise, with_k_edges)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import baikal_style as st  # noqa: E402

CUT = "/home/levos/experiments/data_direction_cut/val"
R0 = "/home/levos/experiments/2026-10-24_track_point/r0_val.npz"
NORM_STD = np.array([1385.5889, 40.128475, 39.014675, 154.53514])
RAMP = ["#BBDBE1", "#69ACC6", "#4A74A4", "#334565"]   # лёд → сумеречный синий: одна гамма, светлота растёт
TRACK = st.ACCENT                                      # терракота: трек не серия, а опора


def prob_of(fmodel, ev, device):
    """Вероятность «сигнал» для каждого хита события."""
    from torch_geometric.data import Batch
    b = Batch.from_data_list([with_k_edges(ev.clone())])
    with torch.no_grad():
        g = featurize(b.to(device))
        x_f, ei, bh, nr = append_master_vertex(g)
        p = F.softmax(fmodel(x_f, ei, nr, return_all=True, batch_hits=bh)[-1], dim=1)[:, 1]
    return p.cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", type=int, default=400)
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--filter", default="fclast_L2_N3_v23_s1")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="/home/levos/experiments/plots/sn_examples.png")
    a = ap.parse_args()

    device = torch.device(a.device)
    fmodel = load_signal_noise(a.filter, device)
    lab = np.load(R0)
    r0_all, n_all = lab["r0"].astype(np.float64), lab["n"].astype(np.float64)

    events = []
    for p in sorted(glob.glob(os.path.join(CUT, "*.pt"))):
        events.extend(torch.load(p, weights_only=False))
        if len(events) >= a.events:
            break
    events = events[:a.events]

    rows = []
    for ev in events:
        pr = prob_of(fmodel, ev, device)
        y = ev.y.numpy()
        pred = (pr > a.thr).astype(int)
        rows.append(dict(ev=ev, pr=pr, y=y, nhit=len(y), nsig=int((y == 1).sum()),
                         fp=int(((pred == 1) & (y == 0)).sum()),
                         fn=int(((pred == 0) & (y == 1)).sum())))

    def has_label(r):
        return not np.isnan(r0_all[int(r["ev"].eid)][0])

    ok = [r for r in rows if has_label(r)]
    clean = sorted([r for r in ok if r["fp"] + r["fn"] == 0], key=lambda r: -r["nsig"])
    wrong = sorted(ok, key=lambda r: -(r["fp"] + r["fn"]))
    poor = sorted([r for r in ok if r["nsig"] >= 3], key=lambda r: r["nsig"])
    picks = [("сеть не ошиблась", clean[0] if clean else ok[0]),
             ("больше всего ошибок", wrong[0]),
             ("меньше всего сигнальных хитов", poor[0])]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("baikal_seq", RAMP)
    fig, axes = plt.subplots(2, 3, figsize=(13.6, 7.8))
    fig.patch.set_facecolor(st.SURFACE)

    for col, (title, r) in enumerate(picks):
        ev, pr, y = r["ev"], r["pr"], r["y"]
        raw = ev.x[:, 1:5].numpy().astype(np.float64) * NORM_STD
        t_ns, pos = raw[:, 0], raw[:, 1:4]
        eid = int(ev.eid)
        r0, n = r0_all[eid], n_all[eid] / np.linalg.norm(n_all[eid])
        dp = pos - r0
        s = dp @ n
        rho = np.linalg.norm(dp - s[:, None] * n[None, :], axis=1)
        sig, noi = y == 1, y == 0

        # верх: событие как оно есть — глубина против времени; сигнал здесь выстраивается в линию
        ax = axes[0][col]
        st.setup(ax, fig)
        ax.grid(axis="both", color=st.GRID, lw=0.7)
        ax.scatter(pos[noi, 2], t_ns[noi], c=pr[noi], cmap=cmap, vmin=0, vmax=1, s=52, marker="X",
                   edgecolors=st.SURFACE, linewidths=0.9, zorder=3)
        ax.scatter(pos[sig, 2], t_ns[sig], c=pr[sig], cmap=cmap, vmin=0, vmax=1, s=58, marker="o",
                   edgecolors=st.SURFACE, linewidths=1.2, zorder=4)
        ax.set_xlabel("z, м", color=st.INK2)
        ax.set_ylabel("t, нс", color=st.INK2)
        ax.set_title(title, color=st.INK, fontsize=11, pad=10)
        # числа события — внутри поля: тремя подзаголовками в ряд они налезали друг на друга
        ax.annotate(f"событие {eid}\nхитов {r['nhit']}, сигнальных {r['nsig']}\n"
                    f"ложных {r['fp']}, пропущено {r['fn']}",
                    xy=(0.015, 0.985), xycoords="axes fraction", va="top", ha="left",
                    color=st.INK2, fontsize=8.5,
                    bbox=dict(boxstyle="round,pad=0.35", fc=st.SURFACE, ec=st.GRID, lw=0.8))

        # низ: ответ сети против расстояния хита до истинного трека — видно, где она сомневается
        ax = axes[1][col]
        st.setup(ax, fig)
        ax.grid(axis="both", color=st.GRID, lw=0.7)
        ax.axhline(a.thr, ls="--", color=st.MUTED, lw=1.0, zorder=1)
        ax.scatter(np.maximum(rho[noi], 0.5), pr[noi], c=pr[noi], cmap=cmap, vmin=0, vmax=1, s=52,
                   marker="X", edgecolors=st.SURFACE, linewidths=0.9, zorder=3)
        sc = ax.scatter(np.maximum(rho[sig], 0.5), pr[sig], c=pr[sig], cmap=cmap, vmin=0, vmax=1,
                        s=58, marker="o", edgecolors=st.SURFACE, linewidths=1.2, zorder=4)
        ax.set_xscale("log")
        ax.set_ylim(-0.05, 1.05)
        ax.set_xlabel("расстояние хита до истинного трека, м", color=st.INK2)
        ax.set_ylabel("вероятность «сигнал»", color=st.INK2)
        if col == 0:
            ax.annotate(f"порог {a.thr}", xy=(ax.get_xlim()[0] * 1.15, a.thr + 0.03),
                        color=st.MUTED, fontsize=9)

    fig.subplots_adjust(left=0.055, right=0.90, top=0.855, bottom=0.135, wspace=0.30, hspace=0.42)
    cax = fig.add_axes([0.925, 0.135, 0.016, 0.72])
    cb = fig.colorbar(sc, cax=cax)
    cb.set_label("вероятность «сигнал» по сети", color=st.INK2)
    cb.outline.set_visible(False)
    hs = [plt.Line2D([], [], marker="o", ls="", color=RAMP[3], mec=st.SURFACE, ms=8,
                     label="на самом деле сигнал"),
          plt.Line2D([], [], marker="X", ls="", color=RAMP[1], mec=st.SURFACE, ms=9,
                     label="на самом деле шум")]
    fig.legend(handles=hs, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.48, 0.012))
    fig.suptitle(f"Сеть сигнал/шум {a.filter} на отдельных событиях ката, порог {a.thr}",
                 color=st.INK, fontsize=13, y=0.965)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    fig.savefig(a.out, dpi=170, bbox_inches="tight", facecolor=st.SURFACE)
    print(f"сохранено {a.out}")
    for title, r in picks:
        print(f"{title}: событие {int(r['ev'].eid)}, хитов {r['nhit']}, сигнальных {r['nsig']}, "
              f"ложных {r['fp']}, пропущенных {r['fn']}")
    tot = np.array([[r["fp"], r["fn"], r["nhit"], r["nsig"]] for r in rows]).sum(0)
    print(f"по {len(rows)} событиям: ложных сигналов {tot[0]} на {tot[2] - tot[3]} шумовых хитов, "
          f"пропущено {tot[1]} на {tot[3]} сигнальных; событий без ошибок "
          f"{sum(1 for r in rows if r['fp'] + r['fn'] == 0)}")


if __name__ == "__main__":
    main()
