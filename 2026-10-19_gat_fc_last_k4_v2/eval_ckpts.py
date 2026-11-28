"""Устойчив ли разрыв GATv2 v1 против v2 по ходу обучения: P@R0.95 на стратифицированном test для чекпоинтов
400, 500, 600, 700 у обоих (равное число увиденных событий). Если разрыв держится на всех — это не случайная точка."""
import os, sys
sys.argv = [sys.argv[0]]
exec(open("/home/levos/experiments/2026-10-19_gat_fc_last_k4_v2/eval_strat_gat.py").read().split('print("P@R0.95')[0])
print("P@R0.95, стратифицированный test:", " / ".join(TYPES.values()))
for ep in (400, 500, 600, 700):
    run(V1, lambda b: V1.add_features_21_norm(b), 21, f"{OLD}/checkpoints/model_fc_last_k4_{ep}.pt", f"v1_эпоха{ep}")
    run(V2, lambda b: V2.add_features_v2(b), V2.F2.HIT_DIM, f"{HERE}/checkpoints/gat_fc_last_k4_v2_s0_{ep}.pt", f"v2_эпоха{ep}")
