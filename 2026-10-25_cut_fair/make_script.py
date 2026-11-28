"""Делает train_dir_fair.py: кат при обучении, но без двух побочных эффектов, которыми он портил сравнение.

Повод. Иван Вячеславович 25.10: «мне пока сильно непонятно, почему при обучении на данных с катом итоговые
метрики получаются хуже, чем при обучении на всём… И не получается ли просто, что данных с ката 8-2 мало
для обучения?» Вопрос точный, и ответ, похоже, «да» — но по двум причинам сразу, а не по одной.

Как было устроено сравнение. В `2026-10-23_cut_training/train_dir_cut.py` кат накладывается на УЖЕ собранный
батч из 48 событий: `cut_batch` выбрасывает из него события, не прошедшие 8:2. Кат проходят 16.6 % событий
(на валидации 796 из 4800), поэтому прогон с катом:
  1. учился батчами примерно по 8 событий вместо 48 — градиент вшестеро шумнее;
  2. за те же 818 эпох по 200 шагов увидел примерно 1.3 млн событий вместо 7.9 млн.
То есть «обучение с катом» на деле означало ещё и «батч 8» и «данных вшестеро меньше». Сравнивать с
контролем в таком виде нельзя.

Что меняет флаг --cut-fill: события ката копятся из нескольких сырых батчей, пока не наберётся полный батч
в 48 событий. Тогда у прогона с катом тот же размер батча и то же число событий на шаг, что у контроля, —
отличается только то, какие события ему показывают. Это и есть честное сравнение.

Шаг эпохи считается по сделанным шагам оптимизатора, а не по прочитанным батчам: иначе с накоплением
«эпоха» стала бы вшестеро короче и расписание шага обучения поехало бы.

Второй флаг, --cut-true, делает то же самое, но дёшево: кат проверяется по ИСТИННОЙ разметке прямо в потоке
событий, поэтому батч сразу собирается полным и сеть сигнал/шум на каждом шаге гонять не нужно. Замер 25.10
(`2026-10-25_cut_agreement`) показал, что кат по сети и кат по истине дают одну и ту же выборку — совпадение
99.0 % событий, — так что это не послабление, а ускорение: с --cut-fill шаг занимал 1.2 с против 0.14 с,
то есть прогон растянулся бы на 54 часа. Заодно это буквально то, о чём спрашивал Иван Вячеславович:
«с катом 8-2 по истине».

Чего ни один из флагов не чинит: разных событий ката в данных всего около 1.3 млн против 7.8 млн всех.
За те же 818 эпох прогон с катом увидит каждое событие примерно шесть раз, а контроль — каждое по разу.
Это свойство данных, а не реализации, и его надо проговаривать в выводах.
Запуск на кластере: python3 make_script.py
"""
HERE = "/home/levos/experiments/2026-10-25_cut_fair"
SRC = "/home/levos/experiments/2026-10-23_cut_training/train_dir_cut.py"

DOC = '''"""Копия 2026-10-23_cut_training/train_dir_cut.py с честным катом (2026-10-25_cut_fair).

Флаг --cut-fill: события, прошедшие кат, копятся из нескольких сырых батчей до полного батча. Без него кат
резал батч с 48 событий до ~8, и прогон с катом отличался от контроля не только составом событий, но и
размером батча и количеством увиденных данных. Счётчик эпохи считает шаги оптимизатора, а не батчи.
Без флага скрипт считает ровно то же, что исходник.
"""'''

CUT_TRUE = '''def passes_cut_true(d):
    """Кат 8:2 по ИСТИННОЙ разметке: больше 8 сигнальных хитов не меньше чем на двух гирляндах.
    Гирлянда опознаётся по паре (x, y), как везде в проекте."""
    y = (d.y == 1).numpy()
    if y.sum() <= 8:
        return False
    xy = d.x[y][:, 2:4].tolist()
    return len({(round(a / 0.03), round(b / 0.03)) for a, b in xy}) >= 2


class CutTrueDataset(DirDataset):
    """Тот же поток событий, но наружу выходят только события ката 8:2 по истине.
    Кат применяется ДО сборки батча, поэтому батч всегда полный — в отличие от --cut,
    который режет уже собранный батч с 48 событий примерно до 8."""

    def __iter__(self):
        for d in super().__iter__():
            if passes_cut_true(d):
                yield d


def with_k_edges(data, k=4):'''

FILL = '''            if a.cut_fill:
                # копим события ката до полного батча: иначе кат режет батч с 48 событий до ~8,
                # и прогон с катом учится вшестеро меньшими шагами на вшестеро меньшем числе событий
                buf.extend(batch.to_data_list())
                if len(buf) < a.batch:
                    continue
                batch, buf = Batch.from_data_list(buf[:a.batch]), buf[a.batch:]
'''

s = open(SRC, encoding="utf-8").read()
s = DOC + s[s.index('"""', 3) + 3:]
s = s.replace("def with_k_edges(data, k=4):", CUT_TRUE, 1)
s = s.replace('''    ap.add_argument("--tag", default=None)''',
              '''    ap.add_argument("--cut-fill", action="store_true",
                    help="копить события ката до полного батча (честное сравнение с обучением без ката)")
    ap.add_argument("--cut-true", action="store_true",
                    help="кат 8:2 по истинной разметке прямо в потоке событий: батч сразу полный")
    ap.add_argument("--tag", default=None)''', 1)
s = s.replace('''    train_loader = DataLoader(DirDataset("train"), batch_size=a.batch,
                              num_workers=a.workers, pin_memory=True)
    val_events = fixed_val_set(a.val_size)''',
              '''    train_loader = DataLoader(CutTrueDataset("train") if a.cut_true else DirDataset("train"),
                              batch_size=a.batch, num_workers=a.workers, pin_memory=True)
    val_events = fixed_val_set(a.val_size)
    if a.cut_true:
        val_events = [d for d in val_events if passes_cut_true(d)]
        print(f"кат 8:2 по истине: на val оставлено событий {len(val_events)}/{a.val_size}", flush=True)''', 1)
s = s.replace('''    t_losses, t_errs = [], []
    model.train()
    for i, batch in enumerate(train_loader):
        if cutmodel is not None:
            batch, _ = cut_batch(cutmodel, batch, device, means, stds)
            if batch is None:
                continue
''',
              '''    t_losses, t_errs = [], []
    model.train()
    step, buf = 0, []
    for batch in train_loader:
        if cutmodel is not None:
            batch, _ = cut_batch(cutmodel, batch, device, means, stds)
            if batch is None:
                continue
''' + FILL, 1)
s = s.replace('''        if (i + 1) % a.virtual_epoch == 0:''',
              '''        step += 1
        if step % a.virtual_epoch == 0:''', 1)
s = s.replace('f"phys_edges={a.phys_edges} cut={a.cut} seed={a.seed}\\n")',
              'f"phys_edges={a.phys_edges} cut={a.cut} cut_fill={a.cut_fill} "\n'
              '                f"cut_true={a.cut_true} seed={a.seed}\\n")', 1)
open(f"{HERE}/train_dir_fair.py", "w", encoding="utf-8").write(s)
import ast
ast.parse(s)
for must in ("cut_fill", "--cut-fill", "cut_true", "--cut-true", "CutTrueDataset",
             "cut_true={a.cut_true}", "step % a.virtual_epoch", "buf[:a.batch]"):
    assert must in s, must
assert "enumerate(train_loader)" not in s, "счётчик батчей остался"
assert "(i + 1) % a.virtual_epoch" not in s, "эпоха всё ещё считается по батчам"
print("train_dir_fair.py собран, строк:", s.count("\n") + 1)
