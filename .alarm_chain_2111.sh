#!/bin/bash
# Служебный будильник: ждёт конца цепочки запуска (pid аргументом), собирает итог и pid-файлы —
# завершение ЭТОГО скрипта как фоновой команды будит сессию, чтобы она поставила remote_watch.
# Удалить после отработки.
PID=$1
while kill -0 "$PID" 2>/dev/null; do sleep 60; done
echo "=== цепочка запуска завершилась, хвост журнала:"
tail -12 ~/baikal/.launch_chain_2111.log
if grep -q 'ОБА ПРОГОНА ЗАПУЩЕНЫ' ~/baikal/.launch_chain_2111.log; then
  echo "=== pid-файлы на 62:"
  ssh -o BatchMode=yes -o ConnectTimeout=30 -o ServerAliveInterval=10 -o ServerAliveCountMax=3 cluster62 \
    'cat ~/experiments/2026-11-21_tptres_seed1/tptres_s1.pid ~/experiments/2026-11-21_tres_sham/tres_sham_s0.pid 2>/dev/null; echo ---; ps -u levos -o pid,args | grep train_dir | grep -v grep | cut -c1-100'
fi
echo "=== будильник завершён: поставить remote_watch на оба прогона"
