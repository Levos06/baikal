#!/bin/bash
# Сторож кластеров, живущий ВНЕ сессии Claude (launchd com.lev.baikal-sentinel, раз в 5 минут).
# Зачем: сторож внутри сессии умирает вместе с приложением — в ночь на 22.10 так простояли 12 часов две карты.
# Что делает: читает состояние 62 и 64 и при ИЗМЕНЕНИИ пишет в топик «байкал» группы «Claude Docs».
# Ничего не запускает и не убивает — только читает.
# Разрешение Льва на постоянную настройку в системе получено 22.10.2026.
# 19.11.2026: дебаунс — карта пишется только если её статус держится два среза подряд (10 мин) и
# отличается от последнего ОТПРАВЛЕННОГО. Причина: чужой прогон на 62 с утилизацией, пляшущей вокруг
# порога 5%, давал сообщение каждые 5 минут весь вечер («сторож разрывается», Лев 19.11 21:00).
# Убрана паника «простаивают наши карты»: с 06.11 пустая карта — нормальное состояние, а карты
# с 13.11 не «наши». Рассылка — через текущий скрипт opencode, а не покинутый ~/.claude.
# 20.11.2026 (Лев: «опять спамит»): чужой прогон на 62 флагал медленнее дебаунса и всё равно писал
# каждые 15–30 минут. Убрана утилизация как признак занятости — она и есть источник флапа. Сторож
# следит и пишет ТОЛЬКО за процессами levos: появились/пропали наши — сообщение; чужие занятия
# и освобождения чужих карт молчат всегда.
# 21.11.2026, ночь (Лев: «это что»): 62 после дня молчания ответила в 00:26, и три сентябрьских
# архива с Traceback (переименованных тогда же: ИСПОРЧЕН/NaN/OOM) выглядели «новыми упавшими».
# Лечение двойное: «упал» учитывает только файлы, изменённые за 48 часов (давний крах не новость),
# а список отправленных «упал» постоянный, как реестр карт, — возвращение кластера после обрыва
# связи больше не выдаёт архив за событие.
set -u
export PATH=/usr/bin:/bin:/usr/sbin:/sbin
HOME_DIR="${HOME:-/Users/levossadtchi}"
STATE_DIR="$HOME_DIR/.config/baikal-sentinel"
STATE="$STATE_DIR/state.txt"
LOG="$STATE_DIR/events.log"
TOPIC="$HOME_DIR/.config/opencode/scripts/tg_topic.sh"
mkdir -p "$STATE_DIR"

S62="-o BatchMode=yes -o ConnectTimeout=25 -o StrictHostKeyChecking=accept-new"
KEY="$HOME_DIR/.ssh/id_ed25519_baikal"
ADA="GPU-7dafeba1-b3eb-c748-13b8-6ed8bb89af2c GPU-d2907b92-9115-8ee2-e1f0-546bbcf6b6df"   # наши карты на 64

# Снимок одной машины: строки «карта <uuid> наши=N всего=M» и «прогон <тег> <состояние>».
# Занятость = наличие вычислительного процесса, а не утилизация: утилизация флапает на валидациях
# и у чужих работ, и от неё 19–20.11 был поток сообщений. Сторожа волнуют только процессы levos.
snap62() {
    ssh $S62 -i "$KEY" -o IdentitiesOnly=yes levos@cluster62.inr.ac.ru '
        nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | sort -u | while IFS=, read u p; do
            [ -n "$p" ] || continue
            who=$(ps -o user= -p "$p" 2>/dev/null | tr -d " ")
            echo "${u:0:12}|$([ "$who" = levos ] && echo 1 || echo 0)"
        done | awk -F"|" "{a[\$1]+=\$2; t[\$1]++} END {for (k in a) printf \"карта %s наши=%d всего=%d\n\", k, a[k], t[k]}" | sort
        cd ~/experiments 2>/dev/null || exit 0
        for f in 20*/q6*.txt; do [ -f "$f" ] && tail -1 "$f" | sed "s|^|очередь $f: |"; done
        for f in 20*/out_*.txt; do [ -f "$f" ] && [ -n "$(find "$f" -mtime -2 2>/dev/null)" ] && grep -lE "Traceback|CUDA out of memory" "$f" 2>/dev/null | sed "s|^|упал |"; done
    ' 2>/dev/null
}
snap64() {
    ssh $S62 -o ProxyJump=baikal -i "$KEY" -o IdentitiesOnly=yes levos@cluster64.inr.ac.ru '
        for u in '"$ADA"'; do
            mine=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | grep "$u" | cut -d, -f2 | tr -d " " \
                   | while read p; do ps -o user= -p "$p" 2>/dev/null; done | grep -c levos || true)
            other=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | grep -c "$u" || true)
            echo "карта ${u:0:12} наши=$mine всего=$other"
        done
        cd ~/experiments 2>/dev/null || exit 0
        for f in 20*/q6*.txt; do [ -f "$f" ] && tail -1 "$f" | sed "s|^|очередь $f: |"; done
    ' 2>/dev/null
}

NEW=$( { echo "== 62"; snap62; echo "== 64"; snap64; } )
[ -z "$(echo "$NEW" | grep карта)" ] && exit 0        # обе машины не ответили — не шумим, подождём следующего раза

OLD=""; [ -f "$STATE" ] && OLD=$(cat "$STATE")
printf '%s\n' "$NEW" > "$STATE"
[ -z "$OLD" ] && exit 0                                # первый запуск: только запомнили

# Нормализация карт в строки «кластер|uuid|наши|всего».
norm() { awk '/^== /{c=substr($0,4)} /^карта/{split($0,a," "); our=a[3]; sub(/^наши=/,"",our); tot=a[4]; sub(/^всего=/,"",tot); print c"|"a[2]"|"our"|"tot}'; }
CARDS_NEW=$(printf '%s\n' "$NEW" | norm)
CARDS_OLD=$(printf '%s\n' "$OLD" | norm)

# REP — последний ОТПРАВЛЕННЫЙ статус каждой карты. Нет файла — молча засеиваем текущим:
# Лев и так знает текущее состояние (оно только что прилетело десять раз подряд).
REP="$STATE_DIR/reported.txt"
[ -f "$REP" ] || printf '%s\n' "$CARDS_NEW" > "$REP"

CHANGED=""
REP_UPD=""
while IFS='|' read -r c u our tot; do
    [ -z "$u" ] && continue
    prev=$(printf '%s\n' "$CARDS_OLD" | grep -m1 "^$c|$u|" | cut -d'|' -f3)
    rep=$(grep -m1 "^$c|$u|" "$REP" | cut -d'|' -f3)
    # пишем только если НАШИ процессы на карте стабильно два среза и их число сменилось
    if [ -n "$our" ] && [ "$our" = "$prev" ] && [ "$our" != "$rep" ]; then
        what="наша работа встала"; [ "$our" -gt 0 ] && what="наша работа пошла"
        CHANGED="${CHANGED}карта $u ($c): $what — наши ${rep:-—} -> $our (всего $tot)
"
        REP_UPD="${REP_UPD}$c|$u|$our|$tot
"
    fi
done <<< "$CARDS_NEW"

# упали — только свежие (файл изменён за 48 ч, отфильтровано ещё в снимке) и ещё не
# отправленные; список отправленных постоянный, обрывы связи переживает
FELL_FILE="$STATE_DIR/reported_fell.txt"; touch "$FELL_FILE"
FELL=$(comm -13 <(sort "$FELL_FILE") <(printf '%s\n' "$NEW" | grep '^упал' | sort))
[ -n "$FELL" ] && printf '%s\n' "$FELL" >> "$FELL_FILE"
[ -n "$FELL" ] && CHANGED="${CHANGED}${FELL}
"

# обновляем REP только отправленными картами — мимолётные флапы не считаются
while IFS='|' read -r c u st rest; do
    [ -z "$u" ] && continue
    grep -v "^$c|$u|" "$REP" > "$REP.tmp" 2>/dev/null; mv "$REP.tmp" "$REP"
    printf '%s|%s|%s|%s\n' "$c" "$u" "$st" "$rest" >> "$REP"
done <<< "$REP_UPD"

[ -z "$CHANGED" ] && exit 0
MSG="Сторож кластеров ($(date +%H:%M)): изменилось состояние.

$CHANGED"
printf '%s %s\n' "$(date +'%F %H:%M')" "$(printf '%s' "$CHANGED" | tr '\n' ';')" >> "$LOG"
"$TOPIC" байкал "[байкал] $MSG" >/dev/null 2>&1
