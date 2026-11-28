#!/usr/bin/env python3
"""Сборка train_dir_lad_nocut.py — ступени 0 лестницы: обучение БЕЗ ката, проверка на той же вырезке.

Зачем отдельный скрипт. Ступень 0 отвечает на пункт 1 Ивана Вячеславовича («кат должен быть и при
обучении») на зафиксированных признаках: насколько хуже сеть, обученная по всем событиям, при проверке на
тех же событиях ката. Для этого обучение должно читать полный набор, а валидация — вырезку по сети, то есть
нужны ДВА каталога данных. В закрытом трейнере каталог один, поэтому ключ `--val-dir` добавляется вставками
в копию, а не правкой закрытого кода.

Три вставки, каждая с проверкой «кусок найден ровно один раз».
"""
import hashlib
import pathlib

SRC = pathlib.Path("train_dir_lad.py")
DST = pathlib.Path("train_dir_lad_nocut.py")
SRC_MD5 = "4d15bafbd08827057b95cb257aa7194a"

text = SRC.read_text(encoding="utf-8")
got = hashlib.md5(SRC.read_bytes()).hexdigest()
assert got == SRC_MD5, f"исходник не тот: {got}"


def sub(old, new, что):
    global text
    assert text.count(old) == 1, f"[{что}] кусок найден {text.count(old)} раз, а не один"
    text = text.replace(old, new)


# 1. Ключ: каталог валидации отдельно от каталога обучения.
sub('''    ap.add_argument("--data-dir", default=DATA_DIR,''',
    '''    ap.add_argument("--val-dir", default=None,
                    help="каталог, из которого берётся валидация, если он НЕ тот же, что для обучения: "
                         "так ступень 0 учится по всем событиям, а проверяется на событиях ката")
    ap.add_argument("--data-dir", default=DATA_DIR,''',
    "ключ --val-dir")

# 2. Валидация строится из своего каталога. DirDataset("train") уже создан строкой выше и запомнил свой
#    путь, а fixed_val_set читает глобальную переменную в момент вызова — поэтому подмена тут безопасна;
#    значение всё равно возвращается на место сразу после.
sub('''    val_events = fixed_val_set(a.val_size)''',
    '''    if a.val_dir:
        DATA_DIR, _saved_dir = a.val_dir, DATA_DIR
        val_events = fixed_val_set(a.val_size)
        DATA_DIR = _saved_dir
        print(f"обучение из {a.data_dir}, валидация из {a.val_dir}", flush=True)
    else:
        val_events = fixed_val_set(a.val_size)''',
    "валидация из своего каталога")

# 3. Шапка лога: каталог валидации должен читаться из самого лога.
sub('''                f"feat=v2.3 data_dir={a.data_dir} seed={a.seed}\\n")''',
    '''                f"feat=v2.3 data_dir={a.data_dir} val_dir={a.val_dir} seed={a.seed}\\n")''',
    "поле val_dir в шапке лога")

DST.write_text(text, encoding="utf-8")
print(f"{DST} собран, строк {len(text.splitlines())}, md5 {hashlib.md5(DST.read_bytes()).hexdigest()}")
