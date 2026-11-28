#!/usr/bin/env bash
# Повтор скана по выборкам «все» и «кат» после правки отбора (шарды лежат по типам — брать из каждого поровну). 62/4080.
cd "$(dirname "$0")" || exit 1
U=GPU-c62af6ba-5110-f7e1-c117-90bae7bf2ea9
for sel in cut all; do
  echo "$(date +%F" "%H:%M) старт скан $sel (исправленный отбор)"
  CUDA_VISIBLE_DEVICES="$U" python3 causal_direction.py 300 0.01 4096 "$sel" < /dev/null > "dir_scan_${sel}.out" 2>&1
  echo "$(date +%F" "%H:%M) финиш скан $sel (код $?)"
done
