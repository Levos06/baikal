"""Делает analyze_bins_r0.py — разбор по корзинам для сети, которая кроме направления предсказывает точку трека.

Исходник (2026-10-21_soft_filter_direction/analyze_bins.py) не правится. Отличия только вынужденные:
- модель собирается с `predict_r0` по весу из заголовка лога (голова выдаёт 7 чисел, а не 4);
- σ читается из колонки 3 при ЛЮБОМ числе выходов ≥ 4: в исходнике стояло строгое «== 4», и для
  семивыходной головы отбор по σ молча превращался в прочерк.
Корзины, выборка событий и способ счёта не трогаются — числа сравнимы с таблицей по остальным моделям.
Запуск на кластере: python3 make_analyze.py
"""
HERE = "/home/levos/experiments/2026-10-24_r0_loss"
SRC = "/home/levos/experiments/2026-10-21_soft_filter_direction/analyze_bins.py"

s = open(SRC, encoding="utf-8").read()
s = ('"""Копия 2026-10-21_soft_filter_direction/analyze_bins.py для сети с предсказанием точки трека\n'
     '(2026-10-24_r0_loss). Корзины и выборка те же, чтобы числа были сравнимы с остальными моделями.\n'
     '"""' + s[s.index('"""', 3) + 3:])
s = s.replace("from train_direction import", "from train_dir_r0 import", 1)
s = s.replace('''                      fc_period=int(g("fc_period", "0")), phys_edges=g("phys_edges") == "True").to(dev)''',
              '''                      fc_period=int(g("fc_period", "0")), phys_edges=g("phys_edges") == "True",
                      predict_r0=float(g("r0_weight", "0")) > 0).to(dev)''', 1)
s = s.replace("            if o.size(1) == 4:", "            if o.size(1) >= 4:   # у головы с точкой трека выходов 7, σ — та же колонка 3", 1)
open(f"{HERE}/analyze_bins_r0.py", "w", encoding="utf-8").write(s)
import ast
ast.parse(s)
for must in ("train_dir_r0", "predict_r0", "o.size(1) >= 4"):
    assert must in s, must
print("analyze_bins_r0.py собран, строк:", s.count("\n") + 1)
