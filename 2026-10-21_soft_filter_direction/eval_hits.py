"""Отбор хитов совместной моделью (NOTES.md, критерий «сигнал/шум»), стратифицированный test, только nuatm и nue2.

Для каждого события: (1) сеть сигнал/шум fclast_L2_N3 даёт вероятность p_f каждому хиту; хиты с p_f > порога остаются,
событие с < 2 оставшимися выбрасывается целиком (как в обучении); (2) сеть направления на оставшихся хитах, её
вспомогательная голова даёт вероятность p_aux; (3) итог по хиту: p_aux для оставшихся, 0 для выброшенных.
P@R0.95 по ВСЕМ хитам событий типа — как у базы сигнал/шум. Рядом: только фильтр (p_f, проверка — должно совпасть
с базой fclast_L2_N3 на этом test: 0.9898 / 0.9895) и произведение p_f · p_aux (разведка, не критерий).
Запуск: python3 eval_hits.py ПАПКА_МОДЕЛИ ТЕГ ПОРОГ
"""
import glob
import re
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader

FOLDER, TAG, THR = sys.argv[1], sys.argv[2], float(sys.argv[3])
sys.argv = sys.argv[:1]
sys.path.insert(0, "/home/levos/experiments/2026-10-21_soft_filter_direction")
sys.path.insert(0, "/home/levos/experiments/2026-10-13_stratified_reeval")
from train_direction import (DirLoopedMPNN, STATS_PATH, add_features_21_norm, append_master_vertex,  # noqa: E402
                             load_signal_noise, run_batch, with_k_edges)
from analyze_strat import Curve  # noqa: E402

dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
st = torch.load(STATS_PATH, weights_only=True)
means, stds = st["means"].to(dev), st["stds"].to(dev)
hdr = open(f"{FOLDER}/train_{TAG}.log", encoding="utf-8").readline()
g = lambda k, d="": (re.search(rf"{k}=(\S+)", hdr) or [None, d])[1]  # noqa: E731
assert g("filter") == "fclast_L2_N3" and g("aux_hit") != "0.0", hdr
m = DirLoopedMPNN(int(g("layers")), int(g("loops")), in_ch=25, aux_hit=True, nll=g("nll") == "True",
                  fc=g("fc", "last"), fc_period=int(g("fc_period", "0")), phys_edges=g("phys_edges") == "True").to(dev)
m.load_state_dict(torch.load(f"{FOLDER}/checkpoints/best_{TAG}.pt", map_location=dev)); m.eval()
fm = load_signal_noise("fclast_L2_N3", dev)

ev = []
for p in sorted(glob.glob("/home/levos/experiments/data_test_strat/test/*.pt")):
    ev.extend(e for e in torch.load(p, weights_only=False) if int(e.typ) in (1, 2))   # 1 nuatm, 2 nue2
ev = [with_k_edges(e) for e in ev]
Y, TYP, EVI, PF, PAUX = [], [], [], [], []
kept_ev = 0
with torch.no_grad():
    for bi, b in enumerate(DataLoader(ev, batch_size=32, shuffle=False)):
        gb = add_features_21_norm(b.clone().to(dev), means, stds)
        x_f, ei, bh, nr = append_master_vertex(gb)
        pf = F.softmax(fm(x_f, ei, nr, return_all=True, batch_hits=bh)[-1], 1)[:, 1].cpu()
        paux = torch.zeros_like(pf)
        keep_all = pf > THR
        out, where = [], []
        for i, d in enumerate(b.to_data_list()):
            lo, hi = int(b.ptr[i]), int(b.ptr[i + 1])
            k = keep_all[lo:hi]
            if k.sum() < 2:
                continue
            idx = torch.arange(lo, hi)[k]
            d.x, d.y, d.lab = d.x[k], d.y[k], d.lab[k]
            out.append(with_k_edges(d)); where.append(idx)
        if out:
            fb = Batch.from_data_list(out)
            _, (outs, hits) = run_batch(m, fb, dev, means, stds, centered=g("centered") == "True")
            paux[torch.cat(where)] = F.softmax(hits[-1], 1)[:, 1].cpu()
            kept_ev += len(out)
        Y.append(b.y.numpy()); TYP.append(b.typ[b.batch].numpy()); EVI.append((b.batch + bi * 32).numpy())
        PF.append(pf.numpy()); PAUX.append(paux.numpy())
Y, TYP, EVI, PF, PAUX = (np.concatenate(a) for a in (Y, TYP, EVI, PF, PAUX))
np.savez(f"{FOLDER}/hits_{TAG}_thr{THR}.npz", y=Y, typ=TYP, ev=EVI, pf=PF, paux=PAUX)
print(f"{TAG}, порог {THR}: событий {len(ev)}, прошли фильтр {kept_ev}; сигнала среди оставленных хитов сохранено "
      f"{((PF > THR) & (Y == 1)).sum() / (Y == 1).sum():.4f}")
print("P@R0.95 по всем хитам событий типа:   nuatm   nue2")
for name, p in (("только фильтр (p_f)", PF), ("совместная модель (p_aux, критерий)", PAUX), ("произведение p_f·p_aux", PF * PAUX)):
    r = [Curve(p[TYP == k], Y[TYP == k], np.ones((TYP == k).sum()), EVI[TYP == k]).p_at_r() for k in (1, 2)]
    print(f"  {name:38s} {r[0]:.4f}  {r[1]:.4f}")
