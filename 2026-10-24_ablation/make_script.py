"""Делает train_dir_abl.py — дословную копию скрипта базового рецепта для прогонов абляции.

Зачем копия, если скрипт не меняется: прогоны абляции — отдельный эксперимент, его логи, веса и очереди
должны лежать в его папке, а код закрытого эксперимента (2026-10-21_soft_filter_direction) не трогается.
Единственное отличие от исходника — заголовок файла и путь папки по умолчанию. Логика не меняется ни в чём:
абляция обязана отличаться от базы только снятым флагом, иначе сравнивать нечего.
Запуск на кластере: python3 make_script.py
"""
HERE = "/home/levos/experiments/2026-10-24_ablation"
SRC = "/home/levos/experiments/2026-10-21_soft_filter_direction/train_direction.py"

DOC = '''"""Дословная копия 2026-10-21_soft_filter_direction/train_direction.py для прогонов абляции
(2026-10-24_ablation, поручение Ивана Вячеславовича 23.10 «разделить aux, σ, затухание шага»).

Код не изменён. Прогоны абляции отличаются от базового рецепта ТОЛЬКО снятым флагом командной строки:
--aux-hit 0 / без --nll / --lr-min равен --lr / без --filter. Базовый рецепт — dir_softfilter_s0,
2.5° в кате; признаки v1 (перегон на v2.3 проверен 25.10 и ничего не меняет).
"""'''

s = open(SRC, encoding="utf-8").read()
s = DOC + s[s.index('"""', 3) + 3:]
s = s.replace('ap.add_argument("--outdir", default="/home/levos/experiments/2026-10-13_direction_k4")',
              f'ap.add_argument("--outdir", default="{HERE}")', 1)
open(f"{HERE}/train_dir_abl.py", "w", encoding="utf-8").write(s)
import ast
ast.parse(s)
# сверка: после снятия заголовка должна отличаться РОВНО одна строка — путь папки
def body(text):
    return text.split('"""', 2)[2]


import difflib
d = [l for l in difflib.unified_diff(body(open(SRC, encoding="utf-8").read()).split("\n"),
                                     body(s).split("\n"), n=0)
     if l[:1] in "+-" and l[:3] not in ("---", "+++")]
assert len(d) == 2 and all("outdir" in l for l in d), d
print("train_dir_abl.py собран, строк:", s.count("\n") + 1)
print("отличие от исходника ровно одно — путь папки по умолчанию")
