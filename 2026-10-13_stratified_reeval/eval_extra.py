"""Досчёт на той же стратифицированной выборке test (16.10): прогон с исправленными
признаками светового конуса (--phys-c) и зёрна последовательного контроля с полносвязным
слоем (группа E). Всё как в eval_strat.py; для phys-c включается тот же флаг, что в обучении.
"""
import sys
sys.path.insert(0, "/home/levos/experiments/2026-10-13_stratified_reeval")
import eval_strat  # noqa: E402
import train_loop  # noqa: E402  (тот же модуль, что импортировал eval_strat)

which = sys.argv[1]
if which == "physc":
    train_loop.PHYS_C = True   # признаки считаются в функциях train_loop, флаг — его глобальная
    eval_strat.GROUPS = {"P": ["fclast_L2_N3_physc_seed1"]}
else:
    eval_strat.GROUPS = {"E_L6N1_fc": ["seq_L6_fc2", "seq_L6_fc2_seed1", "seq_L6_fc2_seed2"]}
eval_strat.main()
