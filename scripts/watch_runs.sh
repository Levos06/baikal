#!/usr/bin/env bash
# Сторож прогонов: завершается (и тем будит сессию), как только на 62 или 64 что-то закончилось, упало
# или наша карта простаивает. Запускать в фоне; после каждого срабатывания — перезапустить.
# Сигналы: новые строки «финиш»/«не запущен» в очередях, Traceback/Error в out_*.txt, карта на 62 пуста 10+ минут.
D=experiments/2026-10-13_direction_k4
J="-o BatchMode=yes -o ConnectTimeout=40 -o ProxyJump=baikal -i $HOME/.ssh/id_ed25519_baikal -o IdentitiesOnly=yes levos@cluster64.inr.ac.ru"
idle62 () {   # сколько карт 62 пусты (< 1 ГБ занято)
  ssh -o BatchMode=yes -o ConnectTimeout=40 baikal "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '\\$1<1000' | wc -l" 2>/dev/null
}
state () {
  a=$(ssh -o BatchMode=yes -o ConnectTimeout=40 baikal "cd ~/$D; cat q62_*.txt 2>/dev/null | grep -cE 'финиш|не запущен'; grep -lE 'Traceback|Error' out_*.txt 2>/dev/null | wc -l" 2>/dev/null | tr '\n' ' ')
  b=$(ssh $J "cd ~/$D; cat q64_*.txt 2>/dev/null | grep -cE 'финиш|не запущен'; grep -lE 'Traceback|Error' out_*.txt 2>/dev/null | wc -l" 2>/dev/null | tr '\n' ' ')
  echo "62[$a] 64[$b]"
}
base=$(state); echo "$(date '+%d.%m %H:%M') исходно: $base"
while true; do
  sleep 300
  cur=$(state)
  case "$cur" in *"[]"*) continue;; esac          # ssh не ответил — не считаем событием
  if [ "$cur" != "$base" ]; then echo "$(date '+%d.%m %H:%M') СОБЫТИЕ: $base -> $cur"; exit 0; fi
  # пустая карта — событие, только если пуста два опроса подряд (между прогонами карта пустеет на загрузку данных)
  i=$(idle62); if [ -n "$i" ] && [ "$i" -gt 0 ]; then
    if [ "${prev_idle:-0}" -gt 0 ]; then echo "$(date '+%d.%m %H:%M') СОБЫТИЕ: на 62 пустых карт: $i (10+ минут)"; exit 0; fi
  fi; prev_idle=${i:-0}
done
