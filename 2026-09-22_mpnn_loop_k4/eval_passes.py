"""Проверка на длинах развёртки, отличных от обучающей.

Берём обученную модель и прогоняем её при N = 1..10 проходов, не переобучая.
Веса в петле общие, поэтому число проходов на инференсе можно менять свободно.

Вопрос, ради которого это делается (план, п. 6.1): расширяет ли подвыборка итераций
в потере рабочий диапазон? Харук: сеть должна давать разумный ответ на любой итерации,
а не только на той длине, на которой её учили.
"""
import argparse, re, torch, numpy as np
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

from train_loop import (LoopedMPNN, MediumDataset, add_features_21_norm,
                        append_master_vertex, calculate_metrics, STATS_PATH)

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True)
ap.add_argument("--max-loops", type=int, default=10)
ap.add_argument("--batches", type=int, default=50)   # столько же, сколько в обучении
ap.add_argument("--device", default="cuda:0")
ap.add_argument("--sample-seed", type=int, default=7,
                help="зерно подвыборки val — одно на все модели, иначе они сравниваются на разных данных")
a = ap.parse_args()

# параметры модели читаем из заголовка её же лога — чтобы не разойтись с обучением
hdr = open(f"train_{a.tag}.log", encoding="utf-8").readline()
g = lambda k, d="": (re.search(rf"{k}=(\S+)", hdr) or [None, d])[1]
layers, loops_tr = int(g("layers")), int(g("loops"))
fc, fc_period = g("fc", "none"), int(g("fc_period", "0"))
feedback, keep_input = g("feedback", "none"), g("keep_input", "False") == "True"
print(f"{a.tag}: layers={layers} обучена на loops={loops_tr} fc={fc} fc_period={fc_period}")

dev = torch.device(a.device)
stats = torch.load(STATS_PATH, weights_only=True)
means, stds = stats["means"].to(dev), stats["stds"].to(dev)

model = LoopedMPNN(21, 2, layers=layers, loops=loops_tr, fc=fc, fc_period=fc_period,
                   feedback=feedback, keep_input=keep_input).to(dev)
model.load_state_dict(torch.load(f"checkpoints/best_{a.tag}.pt", map_location=dev))
model.eval()

# один и тот же набор батчей и для всех длин, и для всех моделей
import random
random.seed(a.sample_seed); np.random.seed(a.sample_seed); torch.manual_seed(a.sample_seed)
loader = DataLoader(MediumDataset("val"), batch_size=48, num_workers=0)
batches = []
for i, b in enumerate(loader):
    if i >= a.batches:
        break
    batches.append(b)
print(f"выборка зафиксирована: {len(batches)} батчей\n")

res = {}
for n in range(1, a.max_loops + 1):
    model.loops = n
    labs, probs = [], []
    with torch.no_grad():
        for b in batches:
            bb = add_features_21_norm(b.clone().to(dev), means, stds)
            x_f, ei_f, b_h, n_r = append_master_vertex(bb)
            out = model(x_f, ei_f, n_r, return_all=True, batch_hits=b_h)[-1]
            probs.extend(F.softmax(out, dim=1)[:, 1].cpu().numpy())
            labs.extend(bb.y.cpu().numpy())
    res[n] = calculate_metrics(np.array(labs), np.array(probs))[2]

if loops_tr not in res:
    print(f'ВНИМАНИЕ: обучающая длина {loops_tr} вне диапазона 1..{a.max_loops}, опорой взята лучшая')
ref = res.get(loops_tr) or max(res.values())
best = max(res, key=res.get)
print(f"{'проходов':>9} | {'P@R0.95':>8} | {'к обуч. длине':>13} |")
for n, v in res.items():
    mark = "  ← обучали на этой длине" if n == loops_tr else ("  ← лучшая длина" if n == best else "")
    print(f"{n:>9} | {v:8.4f} | {v - ref:+13.4f} |{mark}")
print(f"\nсводка {a.tag}: обучена на {loops_tr}, лучшая длина {best} ({res[best]:.4f}), "
      f"на длине 1 теряет {res[1]-ref:+.4f}, на длине {a.max_loops} — {res[a.max_loops]-ref:+.4f}")
