#!/usr/bin/env bash
# Оценка второго зерна мягкого фильтра (dir_softfilter_s1) на 62/4080 после процесса $1:
# направление по корзинам (analyze_bins, 16 000 событий val) и отбор хитов (eval_hits, порог 0.01).
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while kill -0 "$1" 2>/dev/null; do sleep 60; done; sleep 60
U=GPU-c62af6ba-5110-f7e1-c117-90bae7bf2ea9
echo "$(date +%F" "%H:%M) старт analyze_bins dir_softfilter_s1"
CUDA_VISIBLE_DEVICES="$U" python3 analyze_bins.py 16000 dir_softfilter_s1 < /dev/null > bins_soft_s1_16000.out 2>&1
echo "$(date +%F" "%H:%M) финиш analyze_bins (код $?)"
echo "$(date +%F" "%H:%M) старт eval_hits dir_softfilter_s1"
CUDA_VISIBLE_DEVICES="$U" python3 eval_hits.py /home/levos/experiments/2026-10-21_soft_filter_direction dir_softfilter_s1 0.01 \
    < /dev/null > eval_hits_soft_s1.out 2>&1
echo "$(date +%F" "%H:%M) финиш eval_hits (код $?)"
