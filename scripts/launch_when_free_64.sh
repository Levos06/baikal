#!/usr/bin/env bash
# Пускатель ОДНОГО заказанного прогона на кластере 64. Заведён 13.11.2026.
#
# Заказ Льва 13.11: «когда какая-то из наших карт освободится, надо запустить аналог прогона сети
# направление плюс точка с единственным изменением: честная потеря точки — расстояние от точки до
# прямой»; и тут же поправка: **«это не наши карты четыре… давай пока держать одну карту на 62,
# одну на 64. То, что сейчас бежит, пусть добежит, а новый эксп — постараться на 64»**.
#
# Отсюда три отличия от пускателя 11.11 (`launch_when_free.sh`, остаётся как есть):
#   1. смотрит ТОЛЬКО 64 — на 62 ничего не занимает;
#   2. квота: перед пуском проверяет, что на 64 у нас сейчас НЕ СЧИТАЕТСЯ НИЧЕГО. Если наш
#      процесс там уже есть, пускатель не пускает второй и выходит с объяснением;
#   3. берёт только те две карты, на которых мы уже считали раньше. Третья Ada (c6879492) бывает
#      свободна, но она за нами не числилась ни разу — занимать её самовольно нельзя.
#
# Ничего не гасит, ничего не ставит сверх одного прогона, по окончании работы выходит.
set -u
KA=(-o ServerAliveInterval=15 -o ServerAliveCountMax=3)
O64=(-o BatchMode=yes -o ConnectTimeout=25 "${KA[@]}" -o ProxyJump=baikal
     -i "$HOME/.ssh/id_ed25519_baikal" -o IdentitiesOnly=yes)
H64=levos@cluster64.inr.ac.ru
# 14.11.2026: понадобился второму эксперименту (трёхточечная потеря), поэтому что именно пускать
# задаётся снаружи, а значения по умолчанию оставлены теми же, что были 13.11 — старый вызов
# `./scripts/launch_when_free_64.sh` работает как раньше.
DIR=${DIR:-2026-11-13_point_transverse}
SH=${SH:-run_pt.sh}
TAG=${TAG:-pt_tr_s0}
POLL=${POLL:-180}
# WAIT_QUOTA=1 — ЖДАТЬ, пока наш прогон на 64 добежит, вместо выхода. Нужно, когда заказанный
# прогон должен встать на место текущего: 14.11 трёхточка ждёт окончания pt_tr_s0, потому что оба
# ускорителя на 62 заняты Иваном Вячеславовичем и свободной карты нет вообще.
WAIT_QUOTA=${WAIT_QUOTA:-0}

# карты, на которых мы уже считали; порядок — в каком пробовать
CARDS=(
  "GPU-7dafeba1-b3eb-c748-13b8-6ed8bb89af2c|64/Ada-7daf"
  "GPU-d2907b92-9115-8ee2-e1f0-546bbcf6b6df|64/Ada-d290"
)

sshh () { ssh -n "${O64[@]}" "$H64" "$1"; }

# `grep -c` при нуле совпадений печатает 0 И возвращает код 1 — на этом 11.11 пускатель ослеп на
# 30 часов (разбор в launch_when_free.sh). Поэтому `|| true` обязателен, иначе пустая карта
# выглядит обрывом связи. Код 255 от ssh при этом по-прежнему отличим.
is_free () { # is_free <uuid>
  local out mem apps
  out=$(sshh "nvidia-smi --query-gpu=uuid,memory.used --format=csv,noheader,nounits | grep '$1' | cut -d, -f2 | tr -d ' '; \
              echo ---; nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c '$1' || true") || return 2
  mem=$(printf '%s\n' "$out" | sed -n 1p)
  apps=$(printf '%s\n' "$out" | sed -n 3p)
  case "$mem$apps" in ''|*[!0-9]*) return 2;; esac
  [ "$mem" -lt 1000 ] && [ "$apps" -eq 0 ]
}

# Скобка вокруг второй буквы: без неё pgrep -f ловит сам себя (проверено 11.11).
pat () { printf -- '--tag %s[%s]%s' "${1:0:1}" "${1:1:1}" "${1:2}"; }

# Сколько НАШИХ обучений считается на 64 прямо сейчас — это и есть проверка квоты «одна карта».
# 15.11.2026 ПОЧИНЕНО: класс был [a-z_], и шаблон не видел скрипт с цифрой в имени —
# `train_dir_tp_k3.py` (трёхточка) для проверки квоты не существовал, то есть пускатель счёл бы
# занятую карту свободной. Замечено чтением сразу после пуска tp_tr_s0: `pgrep -af` по этому
# шаблону вернул пусто при живом обучении. Добавлены цифры.
ours_on_64 () {
  local n
  n=$(sshh "pgrep -cf -- 'train_dir_[a-z0-9_]*\.py --tag' || true" 2>/dev/null | tail -1)
  case "${n:-x}" in ''|*[!0-9]*) echo -1;; *) echo "$n";; esac
}

echo "$(date '+%d.%m %H:%M') пускатель-64 поднят: жду освобождения одной из двух карт, опрос раз в ${POLL} с"
while :; do
  p=$(pat "$TAG")
  n=$(sshh "pgrep -cf -- '$p'" 2>/dev/null | tail -1); n=${n:-0}
  case "$n" in ''|*[!0-9]*) n=0;; esac
  if [ "$n" -gt 0 ]; then echo "$(date '+%d.%m %H:%M') $TAG уже идёт — выхожу"; exit 0; fi

  busy=$(ours_on_64)
  if [ "$busy" -gt 0 ]; then
    if [ "$WAIT_QUOTA" = 1 ]; then
      echo "$(date '+%d.%m %H:%M') на 64 считается наших обучений: $busy — квота занята, ЖДУ их окончания"
      sleep "$POLL"; continue
    fi
    echo "$(date '+%d.%m %H:%M') на 64 уже считается наших обучений: $busy — квота «одна карта» занята, не пускаю"
    exit 0
  fi

  for c in "${CARDS[@]}"; do
    IFS='|' read -r uuid cname <<< "$c"
    is_free "$uuid" || continue
    echo "$(date '+%d.%m %H:%M') СВОБОДНА $cname -> пускаю $TAG"
    sshh "cd ~/experiments/$DIR && setsid nohup ./$SH '$uuid' 0 > launch_${TAG}.txt 2>&1 < /dev/null & sleep 1; exit 0"
    # ПРОВЕРКА ЧТЕНИЕМ, а не по коду возврата ssh: 07.11 ssh вернул 0 там, где прогон не поднялся
    ok=0
    for i in 1 2 3 4 5 6 7 8 9 10; do
      sleep 20
      n=$(sshh "pgrep -cf -- '$p'" 2>/dev/null | tail -1); n=${n:-0}
      case "$n" in ''|*[!0-9]*) n=0;; esac
      [ "$n" -gt 0 ] && { ok=1; break; }
    done
    if [ "$ok" = 1 ]; then
      echo "$(date '+%d.%m %H:%M') ПОДНЯЛСЯ $TAG на $cname:"
      sshh "pgrep -af -- '$p' | head -1 | cut -c1-130; \
            nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader | grep '$uuid'"
      exit 0
    fi
    echo "$(date '+%d.%m %H:%M') НЕ ПОДНЯЛСЯ $TAG на $cname — хвост launch-файла:"
    sshh "tail -20 ~/experiments/$DIR/launch_${TAG}.txt"
    echo "$(date '+%d.%m %H:%M') дальше не пускаю, разбираться надо глазами"
    exit 1
  done
  echo "$(date '+%d.%m %H:%M') пульс: свободных карт из наших двух на 64 нет"
  sleep "$POLL"
done
