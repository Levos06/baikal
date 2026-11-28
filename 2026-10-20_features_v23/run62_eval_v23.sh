#!/usr/bin/env bash
# Оценка базы на v2.3 (чекпоинт 1800) на стратифицированном test, 62/4090 после обучения ($1 — PID python).
cd "$(dirname "$0")" || exit 1
while kill -0 "$1" 2>/dev/null; do sleep 60; done; sleep 60
echo "$(date +%F" "%H:%M) старт оценки fclast_L2_N3_v23_s0"
CUDA_VISIBLE_DEVICES=GPU-c31602aa-1bd6-c0da-dfad-356eaafd5ecf EVAL_DEV=cuda:0 \
    python3 eval_v23_strat.py fclast_L2_N3_v23_s0 < /dev/null > eval_v23_base.out 2>&1
echo "$(date +%F" "%H:%M) финиш оценки (код $?)"
