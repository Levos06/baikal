#!/usr/bin/env python3
"""Сборка run_tptres.sh из побитовой копии run_tp.sh (пускатель tp_tr_s0).

Меняется ровно: заголовок, имя скрипта, теги, папка данных (нужен шард с полем tres), два новых
ключа и починка кода возврата (в базе `echo "... (код $?)"` всегда печатает 0: подстановка команды
выполняется до того, как раскроется $?).
"""
import hashlib, sys
src = open("src_run_tp.sh").read()
print("md5 источника:", hashlib.md5(src.encode()).hexdigest())
E = []
E.append(("""# Заказ Льва 14.11.2026: предложение Ивана Вячеславовича — набор точек на настоящем треке,
# расстояния от них до предсказанной прямой, усреднённые. Формализация согласована в чате 14.11.
#
# Побитовая копия пускателя run_pl.sh от 11.11, в которой изменены ровно три вещи: имя скрипта,
# тег прогона и этот заголовок. Все ключи — те же: четверной бюджет (3272 эпохи), косинус,
# признаки v2.3, голова σ с блокированным градиентом, вес точки 1, тот же фильтр, тот же перенос,
# то же зерно. Отличие от 11.11 живёт ВНУТРИ скрипта и состоит в одной строке потери.""",
"""# Заказ Льва 17.11.2026: «На свободной карте надо tres с головой точки с трехточечной потерей».
# Восполнение дыры, названной им же 17.11: 16.11 Tres стоял на рецепте БЕЗ головы точки.
#
# Побитовая копия пускателя run_tp.sh (прогон tp_tr_s0 = 1.083° / 0.935 м), в которой изменены
# ровно: имя скрипта, теги, папка данных (нужно поле tres), два ключа Tres и этот заголовок.
# Все остальные ключи — те же, до последней цифры, и зерно то же. Карта та же, Ada-7daf.
# Папка данных другая по необходимости: события в ней те же (986 519 / 23 891 и 86 745 039 хитов
# сверены при сборке 16.11), добавлено поле t_res по хиту."""))
E.append(("DATA=/home/levos/experiments/data_direction_cutnet\n",
          "DATA=/home/levos/experiments/data_direction_cutnet_tres\n"))
E.append(("  TAG=smoke_tp_s$SEED", "  TAG=smoke_tptres_s$SEED"))
E.append(("  TAG=cpusmoke_tp_s$SEED", "  TAG=cpusmoke_tptres_s$SEED"))
E.append(("  TAG=tp_tr_s$SEED", "  TAG=tptres_s$SEED"))
E.append(("python3 train_dir_tp_k3.py", "python3 train_dir_tp_tres.py"))
E.append(("    --aux-hit 1.0 --sig-block --sig-w 1.0 --point-weight 1.0 \\",
          "    --aux-hit 1.0 --sig-block --sig-w 1.0 --point-weight 1.0 \\\n"
          "    --tres-weight 1.0 --tres-tau 10.0 \\"))
E.append(('echo "$(date +%F" "%H:%M) финиш $TAG (код $?)"',
          'C=$?\necho "$(date +%F" "%H:%M) финиш $TAG (код $C)"'))
out = src
for i, (o, n) in enumerate(E, 1):
    c = out.count(o)
    if c != 1:
        sys.exit(f"ЗАМЕНА {i}: вхождений {c}, нужно одно:\n{o[:120]}")
    out = out.replace(o, n)
open("run_tptres.sh", "w").write(out)
print("замен:", len(E), "md5 результата:", hashlib.md5(out.encode()).hexdigest())
