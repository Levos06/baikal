#!/usr/bin/env python3
# Поэвентный дамп с сезоном: eval_by_type.py + eid + угол каждого прохода + медиана |Δt_res|
# по сигнальным хитам события. Протокол val воспроизводится дословно (fixed_val_set 4800 +
# фильтр fclast_L2_N3_v23_s1/0.5 + r0-таблица); критерий совпадения с прежними дампами v2 —
# в NOTES.md эксперимента 2026-11-26_season_recount. Скрипты прогонов не правятся.
import argparse, importlib.util, os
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
ap.add_argument("--tres", action="store_true", help="модель с головой t_res (tptres/tres)")
ap.add_argument("--nll", action="store_true", help="без головы точки (контроль и tres)")
ap.add_argument("--out", required=True, help="npz для поэвентного дампа")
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

# r0-таблица: у NLL-скриптов (lad/tres) load_r0 нет — читаем тот же npz напрямую
if hasattr(T, "load_r0"):
    r0 = T.load_r0("val")
else:
    d = np.load("/home/levos/experiments/2026-10-24_track_point/r0_val.npz")
    r0 = torch.from_numpy(d["r0"].astype(np.float32))

val_events = T.fixed_val_set(a.val_size)
fmodel = T.load_signal_noise(a.filter, device)
kept = []
for b in DataLoader(val_events, batch_size=a.batch, shuffle=False):
    fb, s_ = T.filter_batch(fmodel, b, device, a.filter_thr)
    if fb is not None:
        kept.extend(fb.to_data_list())
print(f"val: событий {len(kept)} из {len(val_events)} (после фильтра)", flush=True)

ang_p, miss, lens, typ, goodm, eids, tres_ev = [], [], [], [], [], [], []
th_err, th_true, th_ev = [], [], []
n_ev_done = 0  # глобальный счётчик событий: th_ev должен быть сквозным, а не побатчевым
with torch.no_grad():
    for b in DataLoader(kept, batch_size=a.batch, shuffle=False):
        batch, res = T.run_batch(model, b, device, centered=True)
        outs = res[0] if isinstance(res, tuple) else res
        tr_outs = None
        if a.tres and isinstance(res, tuple) and len(res) >= 2:
            tr_outs = res[-1]  # последний блок — голова t_res (и у tres, и у tptres)
        n_ev = outs[-1].size(0)
        eids.append(batch.eid.cpu().numpy())
        for k, o in enumerate(outs):
            av = torch.rad2deg(T.angle_rad(o[:, :3], batch.n)).cpu().numpy()
            if len(ang_p) <= k:
                ang_p.append([])
            ang_p[k].append(av)
        typ.append(batch.typ.cpu().numpy())
        tgt = r0[batch.eid.cpu()].to(outs[-1].device)
        good = ~torch.isnan(tgt[:, 0])
        goodm.append(good.cpu().numpy())
        if not a.nll and good.any():
            p_pred = batch.anchor + outs[-1][:, -3:] * T.POINT_SCALE
            nd = normalize(outs[-1][:, :3], dim=1)
            miss.append(T.transverse_miss(p_pred[good].double(), tgt[good].double(),
                                          batch.n[good].double()).cpu().numpy())
        # длина трека события: разброс проекций хитов на истинную прямую
        # координаты в метры: x*40.128475, y*39.014675, z*154.53514 (DATA.md)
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
        # медиана |Δt_res| по сигнальным хитам события + поутильный уровень для pooled-медианы
        if tr_outs is not None:
            err = (tr_outs[-1][:, 0].double() - batch.tres.to(outs[-1].device).double()).abs()
            ys = batch.y.to(outs[-1].device)
            sig = ys == 1
            te = torch.full((n_ev,), float("nan"), dtype=torch.float64, device=outs[-1].device)
            for ei in range(n_ev):
                m = (ass == ei) & sig
                if m.any():
                    te[ei] = err[m].double().median()
            tres_ev.append(te.cpu().numpy())
            th_err.append(err[sig].cpu().numpy())
            th_true.append(batch.tres.to(outs[-1].device)[sig].double().cpu().numpy())
            th_ev.append(ass[sig].cpu().numpy() + n_ev_done)
        else:
            tres_ev.append(np.full(n_ev, np.nan))
        n_ev_done += n_ev

angs_all = [np.concatenate(pp) for pp in ang_p]
ang = angs_all[-1]
typ = np.concatenate(typ)
eid = np.concatenate(eids)
lens_c = np.concatenate(lens)
tres_c = np.concatenate(tres_ev)

kw = dict(eid=eid, typ=typ, lens=lens_c, tres_ev=tres_c)
if th_err:
    kw["th_err"] = np.concatenate(th_err)
    kw["th_true"] = np.concatenate(th_true)
    kw["th_ev"] = np.concatenate(th_ev)
for k, arrv in enumerate(angs_all, start=1):
    kw[f"ang_p{k}"] = arrv

print("по проходам: " + " ".join(f"{np.median(a_):.3f}" for a_ in angs_all))
print(f"t_res: медиана |Δt| по сигнальным (per-event) = {np.nanmedian(tres_c):.3f} нс; "
      f"pooled по хитам = {np.median(np.concatenate(th_err)):.3f} нс" if th_err else
      f"t_res: нет головы")

if a.nll:
    print(f"угол ВСЕ: мед={np.median(ang):.3f}  n={len(ang)}")
    print(f"угол nuatm: мед={np.median(ang[typ == 0]):.3f}  угол nue2: мед={np.median(ang[typ == 1]):.3f}")
    np.savez(a.out, ang=ang, **kw)
else:
    g = np.concatenate(goodm)
    ang, typ, lens_c, eid, tres_c, g2 = ang[g], typ[g], lens_c[g], eid[g], tres_c[g], g
    miss_c = np.concatenate(miss)
    angs_all = [a_[g] for a_ in angs_all]
    print(f"угол ВСЕ: мед={np.median(ang):.3f}  n={len(ang)}")
    print(f"угол nuatm: мед={np.median(ang[typ == 0]):.3f}  угол nue2: мед={np.median(ang[typ == 1]):.3f}")
    print(f"промах ВСЕ: мед={np.median(miss_c):.4f}")
    np.savez(a.out, ang=ang, miss=miss_c, good=g2,
             **{**kw, "typ": typ, "eid": eid, "lens": lens_c, "tres_ev": tres_c,
                **{f"ang_p{k}": a_ for k, a_ in enumerate(angs_all, start=1)}})
print("дамп:", a.out)
