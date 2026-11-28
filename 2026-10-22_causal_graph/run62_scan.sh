#!/usr/bin/env bash
# Причинный скан направления по отобранным фильтром хитам: треки в кате и все треки. 62/4080.
cd "$(dirname "$0")" || exit 1
U=GPU-c62af6ba-5110-f7e1-c117-90bae7bf2ea9
for sel in cutnuatm nuatm cut all; do
  echo "$(date +%F" "%H:%M) старт скан $sel"
  CUDA_VISIBLE_DEVICES="$U" python3 causal_direction.py 300 0.01 4096 "$sel" < /dev/null > "dir_scan_${sel}.out" 2>&1
  echo "$(date +%F" "%H:%M) финиш скан $sel (код $?)"
done
