#!/usr/bin/env bash
# Разброс зёрен GATv2 (NOTES.md), cluster64: v2.3 seed 1 на ADA 7daf после MPNN ($1 — PID python),
# v1 seed 1 на ADA d290 после последовательной L6 без полносвязного ($2 — PID python).
cd "$(dirname "$0")" || exit 1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
waitpid () { while kill -0 "$1" 2>/dev/null; do sleep 60; done; sleep 90; }
run () {   # скрипт тег uuid
  echo "$(date +%F" "%H:%M) старт $2 на $3"
  CUDA_VISIBLE_DEVICES="$3" python3 "$1" --tag "$2" --seed 1 < /dev/null > "out_$2.txt" 2>&1
  echo "$(date +%F" "%H:%M) финиш $2 (код $?)"
}
( waitpid "$1"; run train_gat_v23.py gat_v23_s1 GPU-7dafeba1-b3eb-c748-13b8-6ed8bb89af2c ) &
( waitpid "$2"; run train_gat_v1.py gat_v1_s1 GPU-d2907b92-9115-8ee2-e1f0-546bbcf6b6df ) &
wait
