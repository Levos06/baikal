"""Делает train_dir_v23cut.py: признаки v2.3 на СЕГОДНЯШНЕМ рецепте — чистая проверка оси входа.

Зачем. Полка 1.6° устояла против обеих координат ёмкости (2026-10-27_more_loops, more_layers), значит
дальше проверяется вход. Числа по v2.3 уже есть — 2.5 и 2.6° в кате (2026-10-24_direction_v23), — но
сравнивать их с сегодняшними 1.6° нельзя: те прогоны шли по полному набору вместо кат-шардов, с мягким
фильтром 0.01 и со старта с весов сети сигнал/шум. Любая из трёх разниц стоит порядка градуса.

Что меняется против 2026-10-24_direction_v23/train_dir_v23.py (и только это):
- данные: кат-шарды (`data_direction_cut`) вместо полного набора; появляется ключ --data-dir;
- `data_dir=` печатается в заголовке лога. Это прямое следствие вчерашней ошибки: у прогонов 24.10
  ключа в заголовке не было, и по логу нельзя было понять, на чём они шли.

Физических рёбер здесь нет и не нужно: в v2.3 рёбра сами в физических единицах (9 признаков), а
невязка конуса — линейная комбинация поданных dt и tof (разбор в make_script.py линии 24.10).

Запуск на кластере: python3 make_script.py
"""
HERE = "/home/levos/experiments/2026-10-28_input_v23"
# исходник закрытого эксперимента 24.10 лежит здесь копией: на 64 той папки нет, а править её
# нельзя — закрытый код не трогаем (CLAUDE.md). Копия приложена к эксперименту целиком.
SRC = f"{HERE}/src_train_dir_v23.py"

DOC = '''"""Направление на признаках v2.3, обучение по кат-шардам (2026-10-28_input_v23).

Копия 2026-10-24_direction_v23/train_dir_v23.py с единственной содержательной переменой: данные берутся
из папки, заданной ключом --data-dir (по умолчанию кат-шарды `data_direction_cut`), и эта папка пишется
в заголовок лога. Всё остальное — признаки v2.3, класс петли, мастер-вершина, фильтр хитов, потеря —
как в исходнике.

Нужно, чтобы сравнить вход v1 и v2.3 при одном и том же рецепте: сегодняшний рецепт считает по кат-шардам,
а линия v2.3 считалась по полному набору, и прямое сравнение чисел было бы сравнением трёх разниц сразу.
"""'''

s = open(SRC, encoding="utf-8").read()
s = DOC + s[s.index('"""', 3) + 3:]


def sub(old, new):
    global s
    assert s.count(old) == 1, f"не нашёл ровно один раз: {old[:60]!r}"
    s = s.replace(old, new, 1)


sub('DATA_DIR = "/home/levos/experiments/data_direction_nu"',
    'DATA_DIR = "/home/levos/experiments/data_direction_cut"   # по умолчанию кат-шарды; см. --data-dir')

sub('    ap.add_argument("--outdir", default="/home/levos/experiments/2026-10-24_direction_v23")',
    f'    ap.add_argument("--outdir", default="{HERE}")\n'
    '    ap.add_argument("--data-dir", default=DATA_DIR,\n'
    '                    help="папка шардов: кат-шарды или полный набор; пишется в заголовок лога")')

# объявление global — первой строкой main(): ключ --data-dir читает DATA_DIR как значение по
# умолчанию, а Python не разрешает global после первого обращения к имени в той же функции
sub('''def main():
    ap = argparse.ArgumentParser()''',
    '''def main():
    global DATA_DIR
    ap = argparse.ArgumentParser()''')

sub('''    a = ap.parse_args()

    if a.seed is not None:''',
    '''    a = ap.parse_args()
    DATA_DIR = a.data_dir

    if a.seed is not None:''')

sub('                f"feat=v2.3 seed={a.seed}\\n")',
    '                f"feat=v2.3 data_dir={a.data_dir} seed={a.seed}\\n")')

open(f"{HERE}/train_dir_v23cut.py", "w", encoding="utf-8").write(s)
import ast
ast.parse(s)
for must in ("--data-dir", "global DATA_DIR", "data_dir={a.data_dir}", "data_direction_cut"):
    assert must in s, f"пропало: {must}"
assert "phys_edges" not in s, "в линии v2.3 физических рёбер быть не должно"
print("train_dir_v23cut.py собран, строк:", s.count("\n") + 1)
