#!/usr/bin/env bash
# Сторож прогонов, версия 2 (19.10): то же, что watch_runs.sh, но смотрит все папки экспериментов ~/experiments/20*/ (было — две:
# направления и сигнал/шум), очереди q6[24]_*.txt и out_*.txt.
# Завершается (будит сессию), когда что-то закончилось, упало или карта на 62 пуста 10+ минут.
D1=experiments/2026-10-13_direction_k4
D2=experiments/2026-09-22_mpnn_loop_k4
O=(-o BatchMode=yes -o ConnectTimeout=40 -o ProxyJump=baikal -i "$HOME/.ssh/id_ed25519_baikal" -o IdentitiesOnly=yes)
CNT="for d in ~/experiments/20*/; do cd \$d; cat q6[24]_*.txt 2>/dev/null; done | grep -cE 'финиш|не запущен'; \
     for d in ~/experiments/20*/; do cd \$d; grep -lE 'Traceback|Error' out_*.txt 2>/dev/null; done | wc -l"
idle62 () {
  ssh -o BatchMode=yes -o ConnectTimeout=40 baikal "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '\$1<1000' | wc -l" 2>/dev/null
}
state () {
  a=$(ssh -o BatchMode=yes -o ConnectTimeout=40 baikal "$CNT" 2>/dev/null | tr '\n' ' ')
  b=$(ssh "${O[@]}" levos@cluster64.inr.ac.ru "$CNT" 2>/dev/null | tr '\n' ' ')
  echo "62[$a] 64[$b]"
}
base=$(state); echo "$(date '+%d.%m %H:%M') исходно: $base"
while true; do
  sleep 300
  cur=$(state)
  case "$cur" in *"[]"*) continue;; esac
  if [ "$cur" != "$base" ]; then echo "$(date '+%d.%m %H:%M') СОБЫТИЕ: $base -> $cur"; exit 0; fi
  i=$(idle62); if [ -n "$i" ] && [ "$i" -gt 0 ]; then
    if [ "${prev_idle:-0}" -gt 0 ]; then echo "$(date '+%d.%m %H:%M') СОБЫТИЕ: на 62 пустых карт: $i (10+ минут)"; exit 0; fi
  fi; prev_idle=${i:-0}
done
