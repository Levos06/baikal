"""Делает analyze_bins_v23.py — тот же разбор по корзинам, но для сети на признаках v2.3.

Исходник (2026-10-21_soft_filter_direction/analyze_bins.py) не правится: он относится к закрытому
эксперименту. Отличия только вынужденные — импорт из train_dir_v23, отсутствие статистик признаков v1
(в v2.3 они внутри модуля признаков) и отсутствие флага физических рёбер.

Корзины, выборка событий и способ счёта не трогаются вовсе: числа должны быть сравнимы с таблицей
по моделям на v1 (bins_*_16000.npz).
Запуск на кластере: python3 make_analyze.py
"""
HERE = "/home/levos/experiments/2026-10-24_direction_v23"
SRC = "/home/levos/experiments/2026-10-21_soft_filter_direction/analyze_bins.py"

s = open(SRC, encoding="utf-8").read()
s = ('"""Копия 2026-10-21_soft_filter_direction/analyze_bins.py для сети на признаках v2.3\n'
     '(2026-10-24_direction_v23). Корзины и выборка те же, чтобы числа были сравнимы с моделями на v1.\n'
     '"""' + s[s.index('"""', 3) + 3:])
s = s.replace('''from train_direction import (DATA_DIR, DirLoopedMPNN, STATS_PATH, angle_rad, filter_batch,  # noqa: E402
                             load_signal_noise, run_batch, with_k_edges)''',
              '''sys.path.insert(0, "/home/levos/experiments/2026-10-24_direction_v23")
from train_dir_v23 import (DATA_DIR, IN_DIM, DirLoopedMPNN, angle_rad, filter_batch,  # noqa: E402
                           load_signal_noise, run_batch, with_k_edges)''', 1)
s = s.replace('''st = torch.load(STATS_PATH, weights_only=True)
means, stds = st["means"].to(dev), st["stds"].to(dev)
''', "", 1)
s = s.replace('''    m = DirLoopedMPNN(int(g("layers")), int(g("loops")), in_ch=25 if g("centered") == "True" else 21,
                      aux_hit=float(g("aux_hit", "0")) > 0, nll=g("nll") == "True", fc=g("fc", "last"),
                      fc_period=int(g("fc_period", "0")), phys_edges=g("phys_edges") == "True").to(dev)''',
              '''    m = DirLoopedMPNN(int(g("layers")), int(g("loops")),
                      in_ch=IN_DIM + 4 if g("centered") == "True" else IN_DIM,
                      aux_hit=float(g("aux_hit", "0")) > 0, nll=g("nll") == "True", fc=g("fc", "last"),
                      fc_period=int(g("fc_period", "0"))).to(dev)''', 1)
s = s.replace('b, _ = filter_batch(fm, b, dev, means, stds, float(g("filter_thr", "0.5")))',
              'b, _ = filter_batch(fm, b, dev, float(g("filter_thr", "0.5")))', 1)
s = s.replace('bb, res = run_batch(m, b, dev, means, stds, centered=g("centered") == "True")',
              'bb, res = run_batch(m, b, dev, centered=g("centered") == "True")', 1)
open(f"{HERE}/analyze_bins_v23.py", "w", encoding="utf-8").write(s)
import ast
ast.parse(s)
for gone in ("STATS_PATH", "means, stds", "phys_edges"):
    assert gone not in s, gone
assert "train_dir_v23" in s
print("analyze_bins_v23.py собран, строк:", s.count("\n") + 1)
