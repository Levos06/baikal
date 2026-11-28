#!/usr/bin/env python3
# Разрез метрик угла и промаха по типам событий (nue2/nuatm) с чекпойнтов готовых прогонов.
# Протокол val воспроизводит обучающие скрипты дословно: fixed_val_set(4800) + фильтр
# fclast_L2_N3_v23_s1 (0.5) + r0-таблица истинных треков; объединённые квантили обязаны
# сходиться с журнальными на той же эпохе — это встроенная проверка протокола.
# Скрипт прогонов не правит: каждый импортируется как модуль, весов обучения не касается.
import argparse, importlib.util
import numpy as np
import torch
from torch.nn.functional import normalize
from torch_geometric.loader import DataLoader  # как в обучающих скриптах: коллейт PyG-объектов

ap = argparse.ArgumentParser()
ap.add_argument("--script", required=True, help="обучающий скрипт прогона (импортируется, не запускается)")
ap.add_argument("--ckpt", required=True)
ap.add_argument("--data-dir", required=True)
ap.add_argument("--filter", default="fclast_L2_N3_v23_s1")
ap.add_argument("--filter-thr", type=float, default=0.5)
ap.add_argument("--val-size", type=int, default=4800)
ap.add_argument("--batch", type=int, default=48)
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--tres", action="store_true", help="модель с головой t_res (tptres)")
ap.add_argument("--nll", action="store_true", help="раздел А: угловая NLL, головы точки нет")
ap.add_argument("--out", default=None, help="npz для поэвентного дампа")
a = ap.parse_args()

spec = importlib.util.spec_from_file_location("run", a.script)
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)          # main() под guard'ом — не выполнится
T.DATA_DIR = a.data_dir
device = torch.device(a.device)

def build():
    base = dict(grad_ckpt=False, keep_input=False, in_ch=T.IN_DIM + 4, aux_hit=True,
                nll=a.nll, fc="last", fc_period=0)
    extra = []
    if not a.nll:
        extra += [("predict_point", True), ("sig_block", True)]
    if a.tres:
        extra += [("tres", True)]
    bare = dict(keep_input=False, in_ch=T.IN_DIM + 4, aux_hit=True, nll=a.nll)
    for kw in ([{**base, **dict(extra)}] if extra else []) + [base, bare]:
        try:
            return T.DirLoopedMPNN(2, 3, **kw)
        except TypeError:
            continue
    raise SystemExit("не удалось собрать модель ни с одним набором ключей")

model = build().to(device)
sd = torch.load(a.ckpt, map_location="cpu")
model.load_state_dict(sd, strict=True)   # строгая загрузка = проверка архитектуры
model.eval()

val_events = T.fixed_val_set(a.val_size)
fmodel = T.load_signal_noise(a.filter, device)
kept = []
for b in DataLoader(val_events, batch_size=a.batch, shuffle=False):
    fb, s_ = T.filter_batch(fmodel, b, device, a.filter_thr)
    if fb is not None:
        kept.extend(fb.to_data_list())
r0 = None if a.nll else T.load_r0("val")
print(f"val: событий {len(kept)} из {len(val_events)} (после фильтра)", flush=True)

ang, miss, lens, typ, goodm = [], [], [], [], []
with torch.no_grad():
    for b in DataLoader(kept, batch_size=a.batch, shuffle=False):
        batch, res = T.run_batch(model, b, device, centered=True)
        outs = res[0] if isinstance(res, tuple) else res
        ang.append(torch.rad2deg(T.angle_rad(outs[-1][:, :3], batch.n)).cpu().numpy())
        typ.append(batch.typ.cpu().numpy())
        tgt = r0[batch.eid.cpu()].to(outs[-1].device)
        good = ~torch.isnan(tgt[:, 0])
        goodm.append(good.cpu().numpy())
        if not a.nll and good.any():
            p_pred = batch.anchor + outs[-1][:, -3:] * T.POINT_SCALE
            nd = normalize(outs[-1][:, :3], dim=1)
            miss.append(T.transverse_miss(p_pred[good].double(), tgt[good].double(),
                                          batch.n[good].double()).cpu().numpy())
        # длина трека события: разброс проекций хитов события на истинную прямую
        # координаты хитов — нормированные колонки x,y,z; в метры: x*40.128475, y*39.014675, z*154.53514 (DATA.md)
        n_ev = outs[-1].size(0)
        scale = torch.tensor([40.128475, 39.014675, 154.53514],
                             device=outs[-1].device, dtype=torch.float64)
        xyz = batch.x[:, 2:5].to(outs[-1].device).double() * scale
        ass = getattr(batch, "batch", None)
        if ass is None:
            ass = torch.zeros(xyz.size(0), dtype=torch.long, device=xyz.device)
        ass = ass.to(outs[-1].device)
        nv = batch.n.to(outs[-1].device).double()
        tt = ((xyz - tgt[ass, 0:3]) * nv[ass]).sum(dim=1)
        span = torch.full((n_ev,), float("nan"), dtype=tt.dtype, device=tt.device)
        for ei in range(n_ev):
            msk = ass == ei
            if msk.any():
                span[ei] = tt[msk].max() - tt[msk].min()
        lens.append(span.cpu().numpy())

ang = np.concatenate(ang)
typ = np.concatenate(typ)
lens = np.concatenate(lens)
if a.nll:
    def row(x):
        return f"мед={np.median(x):.3f} q68={np.percentile(x, 68):.3f} q95={np.percentile(x, 95):.3f}"
    print(f"угол ВСЕ:  {row(ang)}   n={len(ang)}")
    print(f"угол nuatm: {row(ang[typ == 0])}  n={(typ == 0).sum()}")
    print(f"угол nue2:  {row(ang[typ == 1])}  n={(typ == 1).sum()}")
    print(f"длина трека: медиана {np.nanmedian(lens):.0f} м, q68={np.nanpercentile(lens, 68):.0f}")
    if a.out:
        np.savez(a.out, ang=ang, typ=typ, lens=lens)
    raise SystemExit(0)
g = np.concatenate(goodm)
ang, typ, lens = ang[g], typ[g], lens[g]
miss = np.concatenate(miss)

def row(x):
    return f"мед={np.median(x):.3f} q68={np.percentile(x, 68):.3f} q95={np.percentile(x, 95):.3f}"

print(f"угол ВСЕ:  {row(ang)}   n={len(ang)}")
print(f"угол nuatm: {row(ang[typ == 0])}  n={(typ == 0).sum()}")
print(f"угол nue2:  {row(ang[typ == 1])}  n={(typ == 1).sum()}")
print(f"промах ВСЕ:  мед={np.median(miss):.4f}  n={len(miss)}")
print(f"промах nuatm: мед={np.median(miss[typ == 0]):.4f}  n={(typ == 0).sum()}")
print(f"промах nue2:  мед={np.median(miss[typ == 1]):.4f}  n={(typ == 1).sum()}")
fin = np.isfinite(lens)
print(f"длина трека: медиана {np.nanmedian(lens):.0f} м")
if a.out:
    np.savez(a.out, ang=ang, miss=miss, typ=typ, lens=lens)
