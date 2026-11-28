#!/usr/bin/env bash
# Пускатель по освобождению карты. Заведён 11.11.2026 по решению Льва «ждём 62 или что-то на 64
# нормальное»: два прогона уже обсуждены и заказаны, но все четыре НАШИ карты держат задачи ivkhar.
#
# Что делает: раз в 3 минуты смотрит четыре наши карты и запускает ОДИН заказанный прогон на первой
# освободившейся, второй — на следующей. Больше ничего: ничего не гасит, ничего не ставит сверх этих
# двух, по окончании работы выходит.
#
# Почему это не «самовольный автозапуск», запрещённый правилами проекта: запрет про прогоны, которых
# Лев не обсуждал. Здесь оба прогона заказаны прямо, названы по именам, критерии назначены до
# запуска; ждём только железа.
#
# Карты: на 62 обе наши, на 64 наших только две Ada (остальные чужие — не трогаем; Tesla P100
# исключена сознательно: на ней четверной бюджет пойдёт около недели).
#
# Очередь: первым уходит pl (точка плюс расстояние между прямыми, четверной бюджет) — у него бюджет
# фиксирован, и чем раньше он начнётся, тем раньше будет число. Вторым pa (терпение 150/400).
set -u
KA=(-o ServerAliveInterval=15 -o ServerAliveCountMax=3)
O62=(-o BatchMode=yes -o ConnectTimeout=20 "${KA[@]}")
O64=(-o BatchMode=yes -o ConnectTimeout=25 "${KA[@]}" -o ProxyJump=baikal
     -i "$HOME/.ssh/id_ed25519_baikal" -o IdentitiesOnly=yes)
H62=baikal
H64=levos@cluster64.inr.ac.ru

# карта: host|uuid|имя для журнала, в порядке предпочтения (быстрее — раньше)
CARDS=(
  "62|GPU-c31602aa-1bd6-c0da-dfad-356eaafd5ecf|62/4090"
  "62|GPU-c62af6ba-5110-f7e1-c117-90bae7bf2ea9|62/4080"
  "64|GPU-7dafeba1-b3eb-c748-13b8-6ed8bb89af2c|64/Ada-7daf"
  "64|GPU-d2907b92-9115-8ee2-e1f0-546bbcf6b6df|64/Ada-d290"
)
# задание: ключ|папка|пускатель|тег — список НЕ меняется, запущенное помечается в DONE
ALLJOBS=(
  "pl|2026-11-11_point_linedist|run_pl.sh|pl_tr_s0"
  "pa|2026-11-11_plateau_pat150|run_pa.sh|pa_tr_s0"
)
DONE=" "
POLL=${POLL:-180}

sshh () { # sshh <62|64> <команда>
  if [ "$1" = 62 ]; then ssh -n "${O62[@]}" "$H62" "$2"; else ssh -n "${O64[@]}" "$H64" "$2"; fi
}

# Карта свободна, если и память пуста, И на ней нет счётных процессов. Два признака: память бывает
# занята дохлым процессом, а процесс виден раньше, чем вырастет память.
#
# ДЕФЕКТ 11–12.11, стоил 13 часов простоя 4090 и 11 часов 4080. `grep -c` при нуле совпадений печатает
# 0 И возвращает код 1 — та же ловушка, что ниже описана для `pgrep -c`, но здесь я её не заметил.
# Код всей составной команды равен коду последней, то есть ssh возвращал 1 РОВНО ТОГДА, когда на карте
# не было ни одной счётной задачи, и `|| return 2` объявлял это ошибкой связи. is_free был структурно
# неспособен сказать «свободна»: пускатель не мог запустить ничего и честно печатал «свободных наших
# карт нет» все 30 часов. Лечение — `|| true` у grep. Код 255 от ssh (обрыв связи) при этом по-прежнему
# отличим от рабочего ответа, так что настоящие обрывы не маскируются.
is_free () { # is_free <host> <uuid>
  local out mem apps
  out=$(sshh "$1" "nvidia-smi --query-gpu=uuid,memory.used --format=csv,noheader,nounits | grep '$2' | cut -d, -f2 | tr -d ' '; \
                   echo ---; nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c '$2' || true") || return 2
  mem=$(printf '%s\n' "$out" | sed -n 1p)
  apps=$(printf '%s\n' "$out" | sed -n 3p)
  case "$mem$apps" in ''|*[!0-9]*) return 2;; esac
  [ "$mem" -lt 1000 ] && [ "$apps" -eq 0 ]
}

# Образец для pgrep со скобкой вокруг второй буквы тега: без неё pgrep -f ловит САМ СЕБЯ — оболочку,
# в чьей командной строке стоит этот же образец. Проверено 11.11: `pgrep -cf -- '--tag pl_tr_s0'`
# давал 1 при отсутствии прогона, а со скобкой даёт 0. Без этой поправки пускатель решил бы, что оба
# прогона уже идут, и вышел бы, не запустив ничего.
pat () { printf -- '--tag %s[%s]%s' "${1:0:1}" "${1:1:1}" "${1:2}"; }

# Идёт ли тег ХОТЬ ГДЕ-ТО: защита от двойного пуска при перезапуске пускателя.
running_anywhere () { # running_anywhere <тег>
  local a b p
  p=$(pat "$1")
  # `pgrep -c` при нуле совпадений печатает 0 И возвращает код 1, поэтому `|| echo 0` добавлял
  # ВТОРОЙ нуль, и сравнение падало с «integer expected». Берём последнюю строку и приводим к числу.
  a=$(sshh 62 "pgrep -cf -- '$p'" 2>/dev/null | tail -1); a=${a:-0}
  b=$(sshh 64 "pgrep -cf -- '$p'" 2>/dev/null | tail -1); b=${b:-0}
  case "$a$b" in ''|*[!0-9]*) a=0; b=0;; esac
  [ "$a" -gt 0 ] || [ "$b" -gt 0 ]
}

# Для pl нужны метки r0 на том хосте, где он пойдёт (на 62 они есть, на 64 их везут).
labels_ready () { # labels_ready <host>
  local n
  n=$(sshh "$1" 'stat -c %s ~/experiments/2026-10-24_track_point/r0_train.npz 2>/dev/null') || return 1
  case "${n:-x}" in ''|*[!0-9]*) return 1;; esac
  [ "$n" -gt 400000000 ]
}

launch () { # launch <host> <uuid> <имя карты> <папка> <пускатель> <тег>
  local host=$1 uuid=$2 cname=$3 dir=$4 sh=$5 tag=$6 ok=0 i p n
  p=$(pat "$tag")
  echo "$(date '+%d.%m %H:%M') СВОБОДНА $cname -> пускаю $tag из $dir"
  sshh "$host" "cd ~/experiments/$dir && setsid nohup ./$sh '$uuid' 0 > launch_${tag}.txt 2>&1 < /dev/null & sleep 1; exit 0"
  # ПРОВЕРКА ЧТЕНИЕМ, а не по коду возврата ssh: 07.11 ssh вернул 0 там, где прогон не поднялся
  for i in 1 2 3 4 5 6 7 8 9 10; do
    sleep 20
    n=$(sshh "$host" "pgrep -cf -- '$p'" 2>/dev/null | tail -1); n=${n:-0}
    case "$n" in ''|*[!0-9]*) n=0;; esac
    if [ "$n" -gt 0 ]; then ok=1; break; fi
  done
  if [ "$ok" = 1 ]; then
    echo "$(date '+%d.%m %H:%M') ПОДНЯЛСЯ $tag на $cname:"
    sshh "$host" "pgrep -af -- '$p' | head -1 | cut -c1-130; \
                  nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader | grep '$uuid'"
    return 0
  fi
  echo "$(date '+%d.%m %H:%M') НЕ ПОДНЯЛСЯ $tag на $cname — хвост launch-файла:"
  sshh "$host" "tail -20 ~/experiments/$dir/launch_${tag}.txt"
  return 1
}

echo "$(date '+%d.%m %H:%M') пускатель поднят: ждём освобождения одной из четырёх наших карт, опрос раз в ${POLL} с"
while :; do
  left=0
  for j in "${ALLJOBS[@]}"; do
    key=${j%%|*}
    case "$DONE" in *" $key "*) continue;; esac
    tag=${j##*|}
    if running_anywhere "$tag"; then
      echo "$(date '+%d.%m %H:%M') $tag уже идёт — вычёркиваю"
      DONE="$DONE$key "
      continue
    fi
    left=$((left + 1))
  done
  [ "$left" -eq 0 ] && break

  for c in "${CARDS[@]}"; do
    IFS='|' read -r host uuid cname <<< "$c"
    is_free "$host" "$uuid" || continue
    # берём первое незапущенное задание, пригодное для этой карты
    picked=""
    for j in "${ALLJOBS[@]}"; do
      key=${j%%|*}
      case "$DONE" in *" $key "*) continue;; esac
      if [ "$key" = pl ] && [ "$host" = 64 ] && ! labels_ready 64; then
        echo "$(date '+%d.%m %H:%M') $cname свободна, но метки r0 на 64 ещё не довезены — $key пропускаю"
        continue
      fi
      picked=$j
      break
    done
    [ -z "$picked" ] && continue
    IFS='|' read -r key dir sh tag <<< "$picked"
    if launch "$host" "$uuid" "$cname" "$dir" "$sh" "$tag"; then
      DONE="$DONE$key "
    else
      echo "$(date '+%d.%m %H:%M') дальше не пускаю, разбираться надо глазами"
      exit 1
    fi
    break
  done

  left=0
  for j in "${ALLJOBS[@]}"; do
    key=${j%%|*}
    case "$DONE" in *" $key "*) continue;; esac
    left=$((left + 1))
  done
  [ "$left" -eq 0 ] && break
  echo "$(date '+%d.%m %H:%M') пульс: в очереди $left, свободных наших карт нет"
  sleep "$POLL"
done
echo "$(date '+%d.%m %H:%M') ВСЁ ЗАПУЩЕНО — пускатель выходит"
