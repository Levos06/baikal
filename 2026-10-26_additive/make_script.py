"""Делает train_dir_add.py: тот же скрипт направления, но читает шарды, нарезанные по кату.

Зачем. Лев 26.10: «дальше давай строить от этой штуки — добавляем к уже хорошей сети, которая без примочек
учится до 2.5°, разные приколы по отдельности». Новая база — честный кат (`2026-10-25_cut_fair`): с нуля,
жёсткий фильтр 0.5, затухание шага, обрезка градиента, центрированные признаки, физические рёбра —
и **2.5° в кате** без вспомогательной потери, без σ и без старта с чужих весов.

Отличие от исходника одно: флаг `--data-dir`, чтобы читать `data_direction_cut` — шарды только из событий
ката (`2026-10-26_cut_shards`). Прежний способ накладывать кат читал шесть шардов на один батч и пять
шестых выбрасывал, отсюда 66 с на эпоху вместо 27. Нарезка это убирает, логика обучения не меняется.

Добавления делаются только флагами командной строки, без правок кода:
  +вспомогательная потеря  --aux-hit 1.0
  +голова σ                --nll
  +мягкий порог фильтра    --filter-thr 0.01   (в базе 0.5)
  +старт с весов           --init-from fclast_L2_N3

Запуск на кластере: python3 make_script.py
"""
HERE = "/home/levos/experiments/2026-10-26_additive"
SRC = "/home/levos/experiments/2026-10-21_soft_filter_direction/train_direction.py"

DOC = '''"""Копия 2026-10-21_soft_filter_direction/train_direction.py с флагом --data-dir
(2026-10-26_additive).

Нужна, чтобы учиться на шардах, нарезанных только из событий ката (`data_direction_cut`). Логика обучения
не изменена ни в чём: кат уже применён к данным, а всё остальное задаётся прежними флагами. База, от
которой идут добавления, — честный кат из 2026-10-25_cut_fair, 2.5° в кате.
"""'''

s = open(SRC, encoding="utf-8").read()
s = DOC + s[s.index('"""', 3) + 3:]
s = s.replace('    ap.add_argument("--tag", default=None)',
              '    ap.add_argument("--data-dir", default=None,\n'
              '                    help="каталог шардов; по умолчанию общий, для кат-прогонов — data_direction_cut")\n'
              '    ap.add_argument("--tag", default=None)', 1)
s = s.replace("    if a.seed is not None:",
              "    if a.data_dir:\n"
              "        global DATA_DIR          # и загрузчик, и фиксированная валидация берут каталог отсюда\n"
              "        DATA_DIR = a.data_dir\n"
              "    if a.seed is not None:", 1)
s = s.replace('nll={a.nll} phys_edges={a.phys_edges} seed={a.seed}\\n")',
              'nll={a.nll} phys_edges={a.phys_edges} "\n'
              '                f"data_dir={a.data_dir} seed={a.seed}\\n")', 1)
s = s.replace('ap.add_argument("--outdir", default="/home/levos/experiments/2026-10-13_direction_k4")',
              f'ap.add_argument("--outdir", default="{HERE}")', 1)
open(f"{HERE}/train_dir_add.py", "w", encoding="utf-8").write(s)
import ast
ast.parse(s)
for must in ("--data-dir", "global DATA_DIR", "data_dir={a.data_dir}"):
    assert must in s, must
print("train_dir_add.py собран, строк:", s.count("\n") + 1)
