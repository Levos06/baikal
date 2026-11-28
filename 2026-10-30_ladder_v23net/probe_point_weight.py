#!/usr/bin/env python3
"""Коэффициент при члене точки — измерением, а не на глаз (ступени 7 и 7а).

Иван Вячеславович 23.10 просил «подобрать коэффициент». Подбирать его прогонами по 7 часов дорого,
а брать на глаз нечестно: потеря у рецепта — θ²/σ² + log σ² в радианах (в журнале она же в градусах,
то есть умножена на 57.3), и член точки |промах|/30 м с ней несопоставим по виду.

Поэтому коэффициент выбирается по ЕДИНСТВЕННОМУ измеримому признаку: по норме градиента, который
каждый член даёт на ОБЩИЕ веса ствола. Правило названо до счёта: берём вес, при котором градиент члена
точки составляет 15–25 % от градиента направления на старте обучения (веса переноса, те же, с которых
пойдёт ступень). Меньше 15 % — голова точки учится слишком медленно и ступень измерит не добавку, а
недоученность; больше 25 % — член точки начинает тянуть ствол и портить угол, то есть мы измеряем цену
коэффициента, а не идеи.

Печатает для набора весов: |g| направления, |g| точки, их отношение и типичные величины членов.
Запуск: python3 probe_point_weight.py --device cuda:0
"""
import argparse
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

import importlib

ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["anchor", "scratch"], required=True,
                help="anchor — ступень 7 (поправка к якорю, поперечный промах); "
                     "scratch — ступень 7а (точка с нуля, расстояние между прямыми)")
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--batches", type=int, default=6)
ap.add_argument("--batch", type=int, default=48)
ap.add_argument("--init-dir", default="/home/levos/experiments/2026-10-24_direction_v23/checkpoints/best_dir_v23_s0.pt")
ap.add_argument("--filter", default="fclast_L2_N3_v23_s1")
ap.add_argument("--filter-thr", type=float, default=0.5)
a = ap.parse_args()

P = importlib.import_module("train_dir_lad_pt" if a.mode == "anchor" else "train_dir_lad_ptnaive")
dev = torch.device(a.device)
model = P.DirLoopedMPNN(2, 3, grad_ckpt=False, keep_input=False, in_ch=P.IN_DIM + 4,
                        aux_hit=True, nll=True, fc="last", fc_period=0, predict_point=True).to(dev)
# Загрузка — та же, что у трейнера после правки 31.10: head.4 шире на три строки точки,
# они ставятся в нуль, остальное переносится как есть.
sd = torch.load(a.init_dir, map_location="cpu")
own = model.state_dict()
assert set(own) == set(sd), "набор ключей весов не совпал"
carried, grown = {}, []
for k, v in sd.items():
    if own[k].shape == v.shape:
        carried[k] = v
        continue
    assert k in ("head.4.weight", "head.4.bias"), f"неожиданное расхождение формы: {k}"
    filled = torch.zeros_like(own[k])
    filled[:v.shape[0]] = v
    carried[k] = filled
    grown.append(k)
model.load_state_dict(carried, strict=True)
print(f"веса переноса: тензоров {len(carried)}, расширено нулями {grown}")
n_par = sum(p.numel() for p in model.parameters())
print(f"параметров {n_par}")

# Общие веса ствола: всё, кроме голов (голова точки и голова хитов градиент дают только себе).
trunk = [p for n, p in model.named_parameters() if not n.startswith(("point_head", "hit_head"))]
print(f"в стволе {len(trunk)} тензоров, {sum(p.numel() for p in trunk)} параметров")

fmodel = P.load_signal_noise(a.filter, dev)
# События берутся из той же фиксированной выборки val, что и у метрик: отношение норм градиента
# не зависит от того, train это или val, а выборка воспроизводима и не трогает обучающий поток
# работающих прогонов.
r0 = {"val": P.load_r0("val")}
loader = DataLoader(P.fixed_val_set(a.batches * a.batch), batch_size=a.batch, shuffle=False)

def gnorm(loss):
    g = torch.autograd.grad(loss, trunk, retain_graph=True, allow_unused=True)
    return torch.sqrt(sum((x ** 2).sum() for x in g if x is not None)).item()

acc = {"dir": [], "pt": [], "ang": [], "miss": []}
model.train()
for i, batch in enumerate(loader):
    if i >= a.batches:
        break
    batch, _ = P.filter_batch(fmodel, batch, dev, a.filter_thr)
    if batch is None:
        continue
    batch, res = P.run_batch(model, batch, dev, centered=True)
    outs, hit_outs = res if isinstance(res, tuple) else (res, None)
    angs = [P.angle_rad(o[:, :3], batch.n) for o in outs]
    ls2 = [o[:, 3].double().clamp(-12, 4) for o in outs]
    l_dir = torch.stack([(ang ** 2 * torch.exp(-l) + l).mean() for ang, l in zip(angs, ls2)]).mean()
    l_dir = l_dir + 0.1 * torch.stack([((o[:, :3].norm(dim=1) - 1) ** 2).mean() for o in outs]).mean()
    l_dir = l_dir + 1.0 * torch.stack([F.cross_entropy(o, batch.y) for o in hit_outs]).mean()
    tgt = r0["val"][batch.eid.cpu()].to(dev)
    good = ~torch.isnan(tgt[:, 0])
    if not good.any():
        continue
    # Член точки берётся ровно тот, который стоит в соответствующем трейнере, вместе с его
    # параметризацией: иначе замерялся бы не тот градиент, которым ступень будет учиться.
    if a.mode == "anchor":
        p_pred = batch.anchor + outs[-1][:, -3:] * P.POINT_SCALE
        miss = P.transverse_miss(p_pred[good].double(), tgt[good].double(), batch.n[good].double())
    else:
        nd = F.normalize(outs[-1][:, :3], dim=1)
        raw = outs[-1][:, -3:] * P.POINT_SCALE
        p_pred = raw - (raw * nd).sum(1, keepdim=True) * nd
        miss = P.line_distance(p_pred[good].double(), nd[good].double(),
                               tgt[good].double(), batch.n[good].double())
    l_pt = (miss / P.POINT_SCALE).mean()
    acc["dir"].append(gnorm(l_dir))
    acc["pt"].append(gnorm(l_pt))
    acc["ang"].append(l_dir.item())
    acc["miss"].append(miss.mean().item())

m = {k: sum(v) / len(v) for k, v in acc.items()}
print(f"\nпо {len(acc['dir'])} батчам: член направления {m['ang']:.3f}, величина члена точки {m['miss']:.1f} м")
print(f"|g| направления на ствол {m['dir']:.4f}, |g| точки при весе 1 {m['pt']:.4f}")
print(f"\n{'вес':>8} {'|g| точки':>11} {'доля от направления':>22}")
for w in (0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 8.0):
    print(f"{w:8.1f} {w * m['pt']:11.4f} {100 * w * m['pt'] / m['dir']:21.1f} %")
print("\nправило (названо до счёта): берём вес с долей 15–25 %")
