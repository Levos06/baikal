#!/usr/bin/env python3
"""Сборка train_dir_auxoff.py из закрытого train_dir_tv23.py тремя видимыми вставками.

Зачем генератор, а не правка руками: закрытый код не правится, а разница между моим прогоном и контролем
`tv23_s0` (1.436°) должна быть видна целиком и быть ровно одной по смыслу — вес подсказки на уровне хита.

Единственная сложность, из-за которой вообще нужен код: в закрытом трейнере голова aux-hit строится по
условию `aux_hit=a.aux_hit > 0`, то есть при нулевом весе её в архитектуре нет, число параметров падает с
2 127 110 до 1 863 427, и строгая загрузка стартовых весов переноса (`strict=True`) законно падает. Поэтому
добавляется ключ `--keep-aux-head`: голова остаётся в архитектуре, веса переноса кладутся целиком и строго,
а подсказка выключается ровно тем, что её член потери умножается на нуль. Градиента на общие веса от неё при
этом нет, а сама голова остаётся точно такой, какой приехала (Adam без weight_decay).
"""
import hashlib
import pathlib

SRC = pathlib.Path("src_train_dir_tv23.py")
DST = pathlib.Path("train_dir_auxoff.py")
SRC_MD5 = "4d15bafbd08827057b95cb257aa7194a"

text = SRC.read_text(encoding="utf-8")
got = hashlib.md5(SRC.read_bytes()).hexdigest()
assert got == SRC_MD5, f"исходник не тот: {got}"


def sub(old, new, что):
    global text
    assert text.count(old) == 1, f"[{что}] кусок найден {text.count(old)} раз, а не один"
    text = text.replace(old, new)


# 1. Ключ: держать голову aux-hit в архитектуре при нулевом весе потери.
sub('''    ap.add_argument("--aux-hit", type=float, default=0.0,
                    help="вес вспомогательной потери сигнал/шум по хитам (0 = выключена)")''',
    '''    ap.add_argument("--aux-hit", type=float, default=0.0,
                    help="вес вспомогательной потери сигнал/шум по хитам (0 = выключена)")
    ap.add_argument("--keep-aux-head", type=int, default=0,
                    help="держать голову aux-hit в архитектуре даже при нулевом весе потери: так выключение "
                         "подсказки не меняет ни число параметров, ни стартовые веса переноса, и разница с "
                         "контролем остаётся ровно одна — член потери умножен на нуль")''',
    "ключ --keep-aux-head")

# 2. Сборка модели: голова строится по весу ИЛИ по ключу. Плюс явная строка в вывод, чтобы режим был
#    виден в out_*.txt, а не только в шапке лога.
sub('''                          aux_hit=a.aux_hit > 0, nll=a.nll, fc=fc, fc_period=fc_period).to(device)''',
    '''                          aux_hit=a.keep_aux_head > 0 or a.aux_hit > 0,
                          nll=a.nll, fc=fc, fc_period=fc_period).to(device)
    if a.keep_aux_head > 0 and a.aux_hit == 0:
        print("подсказка на уровне хита ВЫКЛЮЧЕНА: вес потери 0, голова оставлена в архитектуре — "
              "число параметров и стартовые веса те же, что у контроля", flush=True)''',
    "сборка модели с сохранённой головой")

# 3. Шапка лога: режим должен читаться из самого лога, как и всё остальное.
sub('''                f"norm_pen={a.norm_pen} aux_hit={a.aux_hit} filter={a.filter} filter_thr={a.filter_thr} "''',
    '''                f"norm_pen={a.norm_pen} aux_hit={a.aux_hit} keep_aux_head={a.keep_aux_head} "
                f"filter={a.filter} filter_thr={a.filter_thr} "''',
    "поле keep_aux_head в шапке лога")

DST.write_text(text, encoding="utf-8")
print(f"{DST} собран, строк {len(text.splitlines())}, md5 {hashlib.md5(DST.read_bytes()).hexdigest()}")
