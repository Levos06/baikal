#!/bin/bash
# Служебный сторож цепочки запуска 21.11: ждёт завершения .launch_chain_2111.sh (pid аргументом),
# после чего отправляет хвост её журнала в топик «байкал» и завершается. Удалить после отработки.
PID=$1
while kill -0 "$PID" 2>/dev/null; do sleep 60; done
tail -6 ~/baikal/.launch_chain_2111.log > /tmp/chain_tail.txt
~/.config/opencode/scripts/tg_topic.sh байкал "[байкал] Цепочка запуска двух прогонов (tptres_s1 + tres_sham) завершена. Журнал:

$(cat /tmp/chain_tail.txt)" >/dev/null 2>&1
