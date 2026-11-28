"""Поэвентный дамп для сети 1.7° с головой σ (`add_sigma_s0`, серия добавлений 2026-10-26_additive).

Копия 2026-10-23_metrics_for_ivan/dump_metrics.py, отличия ровно три: другой прогон (жёсткий фильтр 0.5
вместо мягкого 0.01, без вспомогательной потери), чекпоинт берётся из папки серии добавлений, и результат
кладётся под именем прогона. Зачем: пункт 8 Ивана Вячеславовича (кривая отбора по σ в его форме) был
посчитан 23.10 по сети 2.5°; с тех пор лучшая сеть с σ даёт 1.7° в кате, и кривую надо пересчитать по ней.
Запуск: python3 dump_sigma.py [N_СОБЫТИЙ]
"""
import glob
import re
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

N_EV = int(sys.argv[1]) if len(sys.argv) > 1 else 16000
sys.argv = sys.argv[:1]
SOFT = "/home/levos/experiments/2026-10-13_direction_k4"
HERE = "/home/levos/experiments/2026-10-27_sigma_curve"
RUN = "/home/levos/experiments/2026-10-26_additive"
TAG, THR = "add_sigma_s0", 0.5
NORM = np.array([40.128475, 39.014675, 154.53514])     # метры на единицу нормированных x, y, z

sys.path.insert(0, SOFT)
from train_direction import (DATA_DIR, DirLoopedMPNN, STATS_PATH, angle_rad, filter_batch,  # noqa: E402
                             load_signal_noise, run_batch, with_k_edges)

dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
st = torch.load(STATS_PATH, weights_only=True)
means, stds = st["means"].to(dev), st["stds"].to(dev)
hdr = open(f"{RUN}/train_{TAG}.log", encoding="utf-8").readline()
g = lambda k, d="": (re.search(rf"{k}=(\S+)", hdr) or [None, d])[1]  # noqa: E731
model = DirLoopedMPNN(int(g("layers")), int(g("loops")), in_ch=25, aux_hit=False, nll=True,
                      fc=g("fc", "last"), fc_period=int(g("fc_period", "0")),
                      phys_edges=g("phys_edges") == "True").to(dev)
model.load_state_dict(torch.load(f"{RUN}/checkpoints/best_{TAG}.pt", map_location=dev)); model.eval()
fm = load_signal_noise("fclast_L2_N3", dev)


def span(xyz):
    """Максимальное расстояние между модулями, м."""
    if len(xyz) < 2:
        return 0.0
    d = xyz[:, None, :] - xyz[None, :, :]
    return float(np.sqrt((d ** 2).sum(-1)).max())


# События val вне фиксированной выборки 4800, по которой выбиралась эпоха. Типы лежат по шардам
# (первые — nuatm, последние — nue2), поэтому берём из каждого поровну: иначе выборка оказывается
# одного типа — так и вышло в первом прогоне 23.10 (nue2 в кате: 0 событий).
shards = sorted(glob.glob(f"{DATA_DIR}/val/*.pt"))
per = max(1, -(-N_EV // len(shards)))
ev = []
for p in shards:
    ev.extend(torch.load(p, weights_only=False)[4800:4800 + per])
ev = [with_k_edges(e) for e in ev[:N_EV]]
print(f"событий {len(ev)}", flush=True)

rows = {k: [] for k in ("err", "sigma", "typ", "energy", "nsig", "nstr", "len_true", "len_kept", "cut")}
with torch.no_grad():
    for bi, b in enumerate(DataLoader(ev, batch_size=32, shuffle=False)):
        raw = b.to_data_list()
        fb, _ = filter_batch(fm, b.clone(), dev, means, stds, THR)
        kept = fb.to_data_list() if fb is not None else []
        if kept:
            _, res = run_batch(model, fb, dev, means, stds, centered=True)
            outs = res[0] if isinstance(res, tuple) else res
            pred = F.normalize(outs[-1][:, :3].double(), dim=1).cpu()
            sig = outs[-1][:, 3].exp().sqrt().double().cpu()
            n_true = torch.stack([d.n.view(3) for d in kept]).double()
            err = torch.rad2deg(angle_rad(pred, n_true)).numpy()
        ki = 0
        for d in raw:
            x = d.x.numpy().astype(np.float64)
            y = d.y.numpy().astype(np.int64)
            xyz = x[:, 2:5] * NORM
            strings = np.round(x[:, 2] / 0.03).astype(int) * 1000 + np.round(x[:, 3] / 0.03).astype(int)
            matched = ki < len(kept) and abs(float(kept[ki].n.view(3)[0]) - float(d.n.view(3)[0])) < 1e-12
            rows["err"].append(float(err[ki]) if matched else np.nan)
            rows["sigma"].append(float(sig[ki]) if matched else np.nan)
            if matched:
                tk = set(np.round(kept[ki].x.numpy()[:, 1].astype(np.float64), 9))
                kmask = np.array([round(float(v), 9) in tk for v in x[:, 1]])
                ki += 1
            else:
                kmask = np.zeros(len(y), bool)
            rows["len_true"].append(span(xyz[y == 1]))
            rows["len_kept"].append(span(xyz[kmask]))
            rows["typ"].append(int(d.typ)); rows["energy"].append(float(d.energy))
            rows["nsig"].append(int(y.sum())); rows["nstr"].append(len(np.unique(strings[y == 1])))
            rows["cut"].append(int(y.sum() > 8 and len(np.unique(strings[y == 1])) >= 2))
        if bi % 50 == 0:
            print(f"  {bi * 32} событий", flush=True)

out = {k: np.array(v) for k, v in rows.items()}
np.savez(f"{HERE}/metrics_{TAG}.npz", **out)
ok = ~np.isnan(out["err"])
print(f"с предсказанием {ok.sum()} из {len(ok)}; в кате {out['cut'].mean():.1%}")
for k, nm in ((0, "nuatm"), (1, "nue2")):
    m = ok & (out["typ"] == k) & (out["cut"] == 1)
    print(f"  {nm} в кате: {m.sum()} событий, медиана {np.median(out['err'][m]):.2f}°, "
          f"длина трека медиана {np.median(out['len_true'][m]):.0f} м")
