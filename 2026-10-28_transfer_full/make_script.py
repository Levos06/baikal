"""Генератор train_dir_transfer.py из закрытого train_dir_add.py (копия лежит рядом: src_train_dir_add.py).

Зачем генератор, а не правка руками: закрытый код не правится (CLAUDE.md), а изменение должно быть одним и
проверяемым. Здесь оно одно: появляется --init-dir — путь к чекпойнту сети НАПРАВЛЕНИЯ, с весов которой
стартует прогон. Существующий --init-from умеет стартовать только с сети сигнал/шум (путь к её папке в коде
зашит), а нам нужен старт с сети направления, обученной на полном наборе событий.

Веса грузятся целиком и строго (strict=True): архитектура обязана совпадать побитово, иначе прогон падает
сразу, а не учится молча с половиной весов.
"""
import subprocess

s = open("src_train_dir_add.py", encoding="utf-8").read()


def sub(old, new):
    global s
    assert s.count(old) == 1, f"не нашёл ровно один раз: {old[:70]!r}"
    s = s.replace(old, new, 1)


sub('''    ap.add_argument("--init-from", default=None,
                    help="тег сети сигнал/шум, с весов которой стартует ядро (дообучение)")''',
    '''    ap.add_argument("--init-from", default=None,
                    help="тег сети сигнал/шум, с весов которой стартует ядро (дообучение)")
    ap.add_argument("--init-dir", default=None,
                    help="путь к чекпойнту сети НАПРАВЛЕНИЯ, с весов которой стартует прогон "
                         "(перенос с полного набора на шарды ката; архитектура обязана совпадать)")''')

sub('''    if a.init_from:
        model.load_state_dict(init_state(model, load_signal_noise(a.init_from, "cpu").state_dict()))''',
    '''    if a.init_from:
        model.load_state_dict(init_state(model, load_signal_noise(a.init_from, "cpu").state_dict()))
    if a.init_dir:
        # Перенос с полного набора: веса кладутся целиком и строго — расхождение архитектур должно
        # падать здесь, а не оборачиваться тихим обучением с частью весов.
        assert not a.init_from, "--init-dir и --init-from вместе не имеют смысла"
        sd = torch.load(a.init_dir, map_location="cpu")
        model.load_state_dict(sd, strict=True)
        print(f"старт с весов {a.init_dir}", flush=True)''')

sub('f"init_from={a.init_from} lr_min={a.lr_min} clip={a.clip} nll={a.nll} phys_edges={a.phys_edges} "',
    'f"init_from={a.init_from} init_dir={a.init_dir} lr_min={a.lr_min} clip={a.clip} '
    'nll={a.nll} phys_edges={a.phys_edges} "')

open("train_dir_transfer.py", "w", encoding="utf-8").write(s)
subprocess.run(["python3", "-m", "py_compile", "train_dir_transfer.py"], check=True)
print(f"train_dir_transfer.py готов, {len(s.splitlines())} строк; синтаксис проверен")
