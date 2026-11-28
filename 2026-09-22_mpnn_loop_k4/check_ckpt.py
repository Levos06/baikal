"""Контроль: gradient checkpointing обязан давать те же градиенты, что обычный проход.

Сравниваются ДВЕ модели с одинаковыми весами на ОДНОМ батче: с --grad-ckpt и без.
Печатается распределение вердиктов по всем тензорам градиента, а не только итоговое число —
иначе «0 расхождений» может означать, что сравнивать было нечего.
"""
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

from train_loop import (LoopedMPNN, MediumDataset, add_features_21_norm,
                        append_master_vertex, STATS_PATH)

DEV = torch.device("cuda:1")
torch.manual_seed(0)

stats = torch.load(STATS_PATH, weights_only=True)
means, stds = stats["means"].to(DEV), stats["stds"].to(DEV)

loader = DataLoader(MediumDataset("val"), batch_size=8, num_workers=0)
batch = add_features_21_norm(next(iter(loader)).to(DEV), means, stds)
x_f, ei_f, _, n_r = append_master_vertex(batch)

L, N = 4, 3
m_plain = LoopedMPNN(21, 2, layers=L, loops=N, grad_ckpt=False).to(DEV)
m_ckpt = LoopedMPNN(21, 2, layers=L, loops=N, grad_ckpt=True).to(DEV)
m_ckpt.load_state_dict(m_plain.state_dict())          # одинаковые веса — обязательное условие
m_plain.train(); m_ckpt.train()


def grads(model):
    model.zero_grad(set_to_none=True)
    outs = model(x_f, ei_f, n_r, return_all=True)
    loss = torch.stack([F.cross_entropy(o, batch.y) for o in outs]).mean()
    loss.backward()
    return loss.item(), {n: p.grad.detach().clone() for n, p in model.named_parameters()
                         if p.grad is not None}


loss_a, ga = grads(m_plain)
loss_b, gb = grads(m_ckpt)

print(f"потеря: обычный {loss_a:.8f} | checkpoint {loss_b:.8f} | разница {abs(loss_a-loss_b):.2e}")
print(f"тензоров градиента: обычный {len(ga)}, checkpoint {len(gb)}")

verdicts = {"совпало (<1e-6)": 0, "близко (<1e-4)": 0, "РАСХОЖДЕНИЕ": 0, "нет в паре": 0}
worst, worst_name = 0.0, ""
for n in sorted(set(ga) | set(gb)):
    if n not in ga or n not in gb:
        verdicts["нет в паре"] += 1
        continue
    d = (ga[n] - gb[n]).abs().max().item()
    scale = max(ga[n].abs().max().item(), 1e-12)
    rel = d / scale
    if rel > worst:
        worst, worst_name = rel, n
    verdicts["совпало (<1e-6)" if rel < 1e-6 else
             "близко (<1e-4)" if rel < 1e-4 else "РАСХОЖДЕНИЕ"] += 1

print("распределение вердиктов:", verdicts)
print(f"худшее относительное расхождение: {worst:.2e} в {worst_name}")
print("ИТОГ:", "checkpointing корректен" if verdicts["РАСХОЖДЕНИЕ"] == 0 and verdicts["нет в паре"] == 0
      else "ЕСТЬ ПРОБЛЕМА — не использовать")
