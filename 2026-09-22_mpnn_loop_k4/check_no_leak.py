"""Контроль: события в батче не влияют друг на друга.

Событие, посчитанное в одиночку, обязано давать те же логиты, что и оно же внутри батча.
Именно этот контроль ловит ошибку, из-за которой мастер-вершине подавалось среднее мнение
по ВСЕМУ батчу, а не по её событию.
"""
import torch
from torch_geometric.loader import DataLoader
from torch_geometric.data import Batch

from train_loop import (LoopedMPNN, MediumDataset, add_features_21_norm,
                        append_master_vertex, STATS_PATH)

import os
DEV = torch.device(os.environ.get("LEAK_DEV", "cpu"))
torch.manual_seed(0)
stats = torch.load(STATS_PATH, weights_only=True)
means, stds = stats["means"].to(DEV), stats["stds"].to(DEV)

# восемь событий: сначала считаем пачкой, потом каждое отдельно
raw = []
it = iter(DataLoader(MediumDataset("val"), batch_size=1, num_workers=0))
while len(raw) < 8:
    raw.append(next(it).to_data_list()[0])


def run(model, data_list):
    batch = add_features_21_norm(Batch.from_data_list(data_list).to(DEV), means, stds)
    x_f, ei_f, b_h, n_r = append_master_vertex(batch)
    with torch.no_grad():
        outs = model(x_f, ei_f, n_r, return_all=True, batch_hits=b_h)
    return outs[-1], batch.ptr


# полносвязный слой строит граф по батчу — проверяем именно боевую конфигурацию fc="last"
CONFIGS = [("none", False), ("soft", False), ("softc", False), ("gate", False),
           ("hard", False), ("none", True), ("softc", True), ("gate", True)]

for fb, keep in CONFIGS:
    model = LoopedMPNN(21, 2, layers=2, loops=3, feedback=fb, fc="last",
                       keep_input=keep).to(DEV).eval()
    together, ptr = run(model, raw)
    verdicts = {"совпало (<1e-5)": 0, "РАСХОЖДЕНИЕ": 0}
    worst = 0.0
    for i, d in enumerate(raw):
        alone, _ = run(model, [d])
        chunk = together[ptr[i]:ptr[i + 1]]
        diff = (alone - chunk).abs().max().item()
        worst = max(worst, diff)
        verdicts["совпало (<1e-5)" if diff < 1e-5 else "РАСХОЖДЕНИЕ"] += 1
    print(f"feedback={fb:5s} keep_input={str(keep):5s} вердикты по 8 событиям: {verdicts}  худшее расхождение {worst:.2e}"
          f"  -> {'чисто' if verdicts['РАСХОЖДЕНИЕ'] == 0 else 'УТЕЧКА МЕЖДУ СОБЫТИЯМИ'}")
