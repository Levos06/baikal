#!/usr/bin/env bash
# Сторож прогонов, версия 3 (27.10). Отличие от watch_runs2.sh одно, но важное: пустую карту он ищет
# НА ОБЕИХ машинах, а не только на 62. Поводом стала ночь на 27.10: на 64 в 04:53 МСК закончился
# add_init_s0, и карта GPU-d2907b92 простояла 3.7 часа — версия 2 этого не видела по построению.
# Наши карты на 64 только две (7dafeba1 и d2907b92), поэтому пустоту там считаем по ним, а не по всем.
# Завершается (будит сессию), когда что-то закончилось, упало или карта пуста два опроса подряд (10+ минут).
O=(-o BatchMode=yes -o ConnectTimeout=40 -o ProxyJump=baikal -i "$HOME/.ssh/id_ed25519_baikal" -o IdentitiesOnly=yes)
ADA='GPU-7dafeba1-b3eb-c748-13b8-6ed8bb89af2c GPU-d2907b92-9115-8ee2-e1f0-546bbcf6b6df'
CNT="for d in ~/experiments/20*/; do cd \$d; cat q6[24]_*.txt 2>/dev/null; done | grep -cE 'финиш|не запущен'; \
     for d in ~/experiments/20*/; do cd \$d; grep -lE 'Traceback|Error' out_*.txt 2>/dev/null; done | wc -l"
idle62 () {
  ssh -o BatchMode=yes -o ConnectTimeout=40 baikal \
    "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '\$1<1000' | wc -l" 2>/dev/null
}
# На 64 карты общие с другими людьми: считаем пустыми только НАШИ две и только если на них нет процессов.
idle64 () {
  ssh "${O[@]}" levos@cluster64.inr.ac.ru "
    n=0
    for u in $ADA; do
      m=\$(nvidia-smi --query-gpu=uuid,memory.used --format=csv,noheader,nounits | grep \"\$u\" | cut -d, -f2 | tr -d ' ')
      [ -n \"\$m\" ] && [ \"\$m\" -lt 1000 ] && n=\$((n+1))
    done
    echo \$n" 2>/dev/null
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
  i=$(idle62); j=$(idle64)
  tot=$(( ${i:-0} + ${j:-0} ))
  if [ "$tot" -gt 0 ]; then
    if [ "${prev_idle:-0}" -gt 0 ]; then
      echo "$(date '+%d.%m %H:%M') СОБЫТИЕ: пустых карт 62=${i:-?} 64=${j:-?} (10+ минут)"; exit 0
    fi
  fi
  prev_idle=$tot
done
