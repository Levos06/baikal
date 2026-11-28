"""Проверка головы σ на лучшем чекпоинте с σ (dir_best_v1): калибровка, кривая отбора и сравнение
отбора по σ с отбором по числу гирлянд/хитов — не выучила ли сеть просто «считать хиты».
Чекпоинт двухступенчатый: события перед подачей фильтруются той же сетью сигнал/шум, что в обучении."""
import glob
import sys
import numpy as np
import torch
from torch_geometric.loader import DataLoader

sys.path.insert(0, "/home/levos/experiments/2026-10-13_direction_k4")
from train_direction import (DirLoopedMPNN, run_batch, with_k_edges, angle_rad, load_signal_noise,  # noqa
                             filter_batch, STATS_PATH)

torch.set_num_threads(8)
tag, n_ev = sys.argv[1], int(sys.argv[2])
dev = torch.device("cpu")
st = torch.load(STATS_PATH, weights_only=True)
fm = load_signal_noise("fclast_L2_N3", dev)
m = DirLoopedMPNN(2, 3, in_ch=25, nll=True, phys_edges=True)
m.load_state_dict(torch.load(f"checkpoints/best_{tag}.pt", map_location="cpu"))
m.eval()

ev = []
for p in sorted(glob.glob("/home/levos/experiments/data_direction_nu/val/*.pt")):
    ev.extend(torch.load(p, weights_only=False))
pick = np.random.default_rng(11).choice(len(ev), n_ev, replace=False)   # не та выборка, что в обучении
ev = [with_k_edges(ev[i]) for i in np.sort(pick)]

err, ls2, nstr, nsig, ty = [], [], [], [], []
with torch.no_grad():
    for b in DataLoader(ev, batch_size=32):
        fb, _ = filter_batch(fm, b, dev, st["means"], st["stds"], 0.5)
        if fb is None:
            continue
        bb, outs = run_batch(m, fb, dev, st["means"], st["stds"], centered=True)
        o = outs[-1]
        err.append(torch.rad2deg(angle_rad(o[:, :3], bb.n)).numpy())
        ls2.append(o[:, 3].numpy())
        ty.append(bb.typ.numpy())
        for d in fb.to_data_list():
            x = d.x.numpy()
            nstr.append(len({(round(a / 0.03), round(c / 0.03)) for a, c in x[:, 2:4]}))
            nsig.append(len(x))
err, ls2, ty = np.concatenate(err), np.concatenate(ls2), np.concatenate(ty)
nstr, nsig = np.array(nstr), np.array(nsig)
sigma = np.degrees(np.sqrt(np.exp(ls2)))
n = len(err)
np.savez(f"sigma_events_{tag}_{n_ev}.npz", err=err, sigma=sigma, ty=ty, nstr=nstr, nsig=nsig)
print(f"{tag}: событий после фильтра {n} из {n_ev}; медиана ошибки по всем {np.median(err):.1f}°\n")

print("КАЛИБРОВКА: события по квантилям предсказанной σ")
print(f"{'σ, градусы':>16s} {'медиана σ':>10s} {'медиана ошибки':>15s} {'доля событий':>13s}")
qs = np.quantile(sigma, np.linspace(0, 1, 7))
for lo, hi in zip(qs[:-1], qs[1:]):
    mk = (sigma >= lo) & (sigma <= hi)
    print(f"{lo:7.1f}–{hi:6.1f}° {np.median(sigma[mk]):10.1f} {np.median(err[mk]):15.1f} {mk.mean():13.1%}")

print("\nКРИВАЯ ОТБОРА: оставить долю событий с наименьшей σ  |  то же по «богатству» события")
rich = nstr * 1000 + nsig            # больше гирлянд, при равенстве — больше хитов
o_s, o_r = np.argsort(sigma), np.argsort(-rich, kind="stable")
print(f"{'доля':>6s} {'по σ':>8s} {'по гирляндам/хитам':>20s}")
for f in [0.1, 0.2, 0.3, 0.5, 0.7, 1.0]:
    k = max(1, int(f * n))
    print(f"{f:6.0%} {np.median(err[o_s[:k]]):7.1f}° {np.median(err[o_r[:k]]):19.1f}°")
for k_, nm in [(0, "nuatm"), (1, "nue2")]:
    mk = ty == k_
    s, e = sigma[mk], err[mk]
    print(f"\n{nm}: все {np.median(e):.1f}°, уверенная половина {np.median(e[s <= np.median(s)]):.1f}°")
