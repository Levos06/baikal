#!/usr/bin/env bash
# Сторож прогонов, версия 7 (06.11). Версии 2–6 не правятся — их запуски в журнале.
# Повод для версии 7: в ночь на 06.11 на 62 кончился lad_ptb_s2 (02:27 МСК), а версия 6 сообщила об
# этом в 05:31 — карта простояла ТРИ ЧАСА ДЕСЯТЬ МИНУТ. Ровно тот же отказ, из-за которого родилась
# версия 6 (три часа 03.11), и защиты версии 6 его не поймали: ни «ВСТАЛ» (значит последний опрос был
# быстрым), ни «ОСЛЕП» (значит ответы читались). Мак при этом не спал ни разу (pmset: Sleep/Wakes 0),
# а независимый сторож в launchd опрашивал карты все эти три часа и видел их — то есть встала именно
# петля опроса В СЕССИИ, а не связь и не машина. Причину я назвать не могу, поэтому версия 7 делает
# две вещи: чинит найденный дефект и оставляет улики на следующий раз.
# Отличия от версии 6 — два, логика событий не тронута:
#   1. ДЕФЕКТ, найденный при разборе: состояние считало слово «финиш» только в q6[24]_*.txt, а имена
#      файлов очереди давно ушли на q67, q68, q71, q73, q74 — то есть сигнал «прогон завершился» из
#      состояния выпал совсем, и держался он только на списке тегов. Глоб расширен до q*_*.txt.
#   2. Каждый опрос печатает строку «пульс» с временем и длительностью. Если петля встанет снова,
#      в выводе будет видно, на какой минуте она замолчала, — у версии 6 этого следа не осталось.
KA=(-o ServerAliveInterval=15 -o ServerAliveCountMax=3)
O=(-o BatchMode=yes -o ConnectTimeout=20 "${KA[@]}" -o ProxyJump=baikal -i "$HOME/.ssh/id_ed25519_baikal" -o IdentitiesOnly=yes)
ADA='GPU-7dafeba1-b3eb-c748-13b8-6ed8bb89af2c GPU-d2907b92-9115-8ee2-e1f0-546bbcf6b6df'
CNT="for d in ~/experiments/20*/; do cd \$d; cat q*_*.txt 2>/dev/null; done | grep -cE 'финиш|не запущен'; \
     for d in ~/experiments/20*/; do cd \$d; grep -lE 'Traceback|Error' out_*.txt 2>/dev/null; done | wc -l; \
     pgrep -af 'python3 [t]rain_' | sed -n 's/.*--tag \\([^ ]*\\).*/\\1/p' | grep -v '^smoke' | sort -u | tr '\\n' ','"
idle62 () {
  ssh -o BatchMode=yes -o ConnectTimeout=20 "${KA[@]}" baikal \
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
  a=$(ssh -o BatchMode=yes -o ConnectTimeout=20 "${KA[@]}" baikal "$CNT" 2>/dev/null | tr '\n' ' ')
  b=$(ssh "${O[@]}" levos@cluster64.inr.ac.ru "$CNT" 2>/dev/null | tr '\n' ' ')
  echo "62[$a] 64[$b]"
}
base=$(state); echo "$(date '+%d.%m %H:%M') исходно: $base"
while true; do
  sleep 300
  t0=$(date +%s)
  cur=$(state)
  took=$(( $(date +%s) - t0 ))
  echo "$(date '+%d.%m %H:%M') пульс: опрос ${took} с | $cur"
  if [ "$took" -gt "${STALL_MAX:-600}" ]; then
    echo "$(date '+%d.%m %H:%M') СОБЫТИЕ: ВСТАЛ — один опрос занял ${took} с (предел ${STALL_MAX:-600})"
    echo "   последнее читаемое состояние: $base"
    echo "   это не падение прогонов: так выглядит мёртвая связь. Проверить карты руками и перезапустить сторожа."
    exit 0
  fi
  # Пустой ответ любой из машин (связь) — не событие: ждём следующего опроса. НО не молча:
  # BLIND_MAX нечитаемых опросов подряд = сторож ослеп, и об этом надо разбудить (версия 5).
  case "$cur" in
    *"[]"*|*"[ ]"*)
      blind=$(( ${blind:-0} + 1 ))
      if [ "$blind" -ge "${BLIND_MAX:-3}" ]; then
        echo "$(date '+%d.%m %H:%M') СОБЫТИЕ: ОСЛЕП — состояние не читается $blind опросов подряд"
        echo "   последнее читаемое состояние: $base"
        echo "   это не значит, что прогоны упали: скорее всего рвётся связь. Проверить руками."
        exit 0
      fi
      continue;;
  esac
  blind=0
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
