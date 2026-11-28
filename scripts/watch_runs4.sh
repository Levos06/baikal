#!/usr/bin/env bash
# Сторож прогонов, версия 4 (30.10). Версия 3 не правится — она работает и её запуски в журнале.
# Повод для версии 4: утром 30.10 закончился randn_m6_s0, а сторож версии 3 этого не увидел. Причина не в
# нём: у run_randn.sh (единственного из launcher-ов) нет строк echo, поэтому в его q62_randn.txt никогда не
# появляется слово «финиш», а версия 3 считает именно их. Карта тогда не простояла — за прогоном стоял
# ожидатель, — но разбудить меня было нечем, и вердикт прогону я поставил случайно, сам заглянув в логи.
# Отличие от версии 3 одно: кроме слов «финиш» и падений состояние включает СПИСОК ТЕГОВ идущих прогонов,
# прочитанный из командных строк python3 train_*. Он не зависит от того, что launcher печатает: тег пропал
# из списка — прогон закончился, появился — начался. Любая смена списка (в том числе передача карты
# ожидателем) считается событием и будит сессию.
O=(-o BatchMode=yes -o ConnectTimeout=40 -o ProxyJump=baikal -i "$HOME/.ssh/id_ed25519_baikal" -o IdentitiesOnly=yes)
ADA='GPU-7dafeba1-b3eb-c748-13b8-6ed8bb89af2c GPU-d2907b92-9115-8ee2-e1f0-546bbcf6b6df'
CNT="for d in ~/experiments/20*/; do cd \$d; cat q6[24]_*.txt 2>/dev/null; done | grep -cE 'финиш|не запущен'; \
     for d in ~/experiments/20*/; do cd \$d; grep -lE 'Traceback|Error' out_*.txt 2>/dev/null; done | wc -l; \
     pgrep -af 'python3 [t]rain_' | sed -n 's/.*--tag \\([^ ]*\\).*/\\1/p' | grep -v '^smoke' | sort -u | tr '\\n' ','"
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
  # Пустой ответ любой из машин (связь) — не событие: ждём следующего опроса.
  case "$cur" in *"[]"*|*"[ ]"*) continue;; esac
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
