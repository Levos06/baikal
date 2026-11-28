#!/bin/bash
# Цепочка запуска двух прогонов ночи 21.11 (заказ Льва «1 — на одну карту, 2 — на вторую»).
# Сеть до кластеров флапает (banner timeout весь вечер), поэтому каждый шаг — с повторами.
# Шаги: папки на 62 → перенос данных 64→62 → тест перестановки → cpusmoke ×2 → старт ×2 → проверки.
# Служебный скрипт: после успешного запуска обоих прогонов подлежит удалению.
KEY="$HOME/.ssh/id_ed25519_baikal"
S="-o BatchMode=yes -o ConnectTimeout=30 -o ServerAliveInterval=10 -o ServerAliveCountMax=3 -i $KEY -o IdentitiesOnly=yes"
LOG="$HOME/baikal/.launch_chain_2111.log"
G0="GPU-c31602aa-1bd6-c0da-dfad-356eaafd5ecf"   # 62, индекс 0 — tptres_s1
G1="GPU-c62af6ba-5110-f7e1-c117-90bae7bf2ea9"   # 62, индекс 1 — tres_sham_s0
log(){ echo "$(date +%H:%M:%S) $*"; }
step1=; step2=; step3=; step4=; step5=
for i in $(seq 1 240); do
  # 1. папки экспериментов на 62
  if [ -z "$step1" ]; then
    scp $S /tmp/exp21.tar.gz levos@cluster62.inr.ac.ru:/tmp/ 2>>"$LOG" \
      && ssh $S levos@cluster62.inr.ac.ru 'cd ~/experiments && tar xzf /tmp/exp21.tar.gz && chmod +x 2026-11-21_*/run_*.sh && echo OKDIR' 2>>"$LOG" | grep -q OKDIR \
      && { step1=1; log "1/5 папки на 62 выложены"; }
  fi
  # 2. перенос данных на 64 (идемпотентно; скрипт перезаписывается, запуск по pgrep)
  if [ -n "$step1" ] && [ -z "$step2" ]; then
    ssh $S -o ProxyJump=baikal levos@cluster64.inr.ac.ru 'bash -s' <<'EOS' 2>>"$LOG" | grep -q OKPUSH && { step2=1; log "2/5 перенос данных 64->62 запущен"; }
cat > ~/push_tres_to62.sh <<"EOF"
#!/usr/bin/env bash
mkdir /tmp/push_tres.lock 2>/dev/null || { echo "уже идёт"; exit 0; }
export SSH="ssh -o StrictHostKeyChecking=accept-new -o BatchMode=yes -o ConnectTimeout=30"
for i in $(seq 1 60); do
  rsync -a --partial -e "$SSH" /home/levos/experiments/data_direction_cutnet_tres/ \
      levos@cluster62.inr.ac.ru:/home/levos/experiments/data_direction_cutnet_tres/ && { echo "ГОТОВО с попытки $i"; rmdir /tmp/push_tres.lock; exit 0; }
  echo "попытка $i не прошла, сплю 60 с"; sleep 60
done
echo "НЕ УДАЛОСЬ за 60 попыток"; rmdir /tmp/push_tres.lock; exit 1
EOF
chmod +x ~/push_tres_to62.sh
nohup ~/push_tres_to62.sh > ~/push_tres_to62.log 2>&1 &
sleep 2; pgrep -f push_tres_to62.sh >/dev/null && echo OKPUSH
EOS
  fi
  # 3. тест перестановки шама на 62
  if [ -n "$step1" ] && [ -z "$step3" ]; then
    ssh $S levos@cluster62.inr.ac.ru 'cd ~/experiments/2026-11-21_tres_sham && python3 test_sham_perm.py 2>&1 | tail -1' 2>>"$LOG" | grep -q 'ВСЕ ПОРОГИ' \
      && { step3=1; log "3/5 тест перестановки пройден"; }
  fi
  # 4. данные готовы? (лог переноса сказал ГОТОВО и число файлов совпадает)
  if [ -n "$step2" ] && [ -z "$step4" ]; then
    ok=$(ssh $S -o ProxyJump=baikal levos@cluster64.inr.ac.ru 'grep -c ГОТОВО ~/push_tres_to62.log 2>/dev/null' 2>>"$LOG")
    if [ "$ok" = "1" ]; then
      n64=$(ssh $S -o ProxyJump=baikal levos@cluster64.inr.ac.ru 'find ~/experiments/data_direction_cutnet_tres -type f | wc -l' 2>>"$LOG")
      n62=$(ssh $S levos@cluster62.inr.ac.ru 'find ~/experiments/data_direction_cutnet_tres -type f 2>/dev/null | wc -l' 2>>"$LOG")
      [ -n "$n64" ] && [ "$n64" = "$n62" ] && { step4=1; log "4/5 данные на 62 полны ($n62 файлов)"; }
    fi
  fi
  # 5. cpusmoke обоих и старт полных
  if [ -n "$step4" ] && [ -z "$step5" ]; then
    a=$(ssh $S levos@cluster62.inr.ac.ru 'cd ~/experiments/2026-11-21_tres_sham && o=$(./run_tres_sham.sh '"$G1"' 0 cpusmoke 2>&1); echo "$o" | grep -o "код 0"; grep -o "tres_sham=True" train_cpusmoke_tres_sham_s0.log | head -1; grep -c Traceback out_cpusmoke_tres_sham_s0.txt' 2>>"$LOG")
    b=$(ssh $S levos@cluster62.inr.ac.ru 'cd ~/experiments/2026-11-21_tptres_seed1 && o=$(./run_tptres_s1.sh '"$G0"' 1 cpusmoke 2>&1); echo "$o" | grep -o "код 0"; grep -o "seed=1" train_cpusmoke_tptres_s1.log | head -1; grep -c Traceback out_cpusmoke_tptres_s1.txt' 2>>"$LOG")
    log "cpusmoke: шам [$a] / точка+Tres [$b]"
    if echo "$a" | grep -q 'код 0' && echo "$a" | grep -q 'tres_sham=True' && [ "$(echo "$a" | tail -1)" = "0" ]; then
      if echo "$b" | grep -q 'код 0' && echo "$b" | grep -q 'seed=1' && [ "$(echo "$b" | tail -1)" = "0" ]; then
        ssh $S levos@cluster62.inr.ac.ru '
cd ~/experiments/2026-11-21_tptres_seed1 && nohup ./run_tptres_s1.sh '"$G0"' 1 > launcher.log 2>&1 & echo $! > tptres_s1.pid
cd ~/experiments/2026-11-21_tres_sham && nohup ./run_tres_sham.sh '"$G1"' 0 > launcher.log 2>&1 & echo $! > tres_sham_s0.pid
sleep 120
echo "=== tptres_s1 шапка:"; head -2 ~/experiments/2026-11-21_tptres_seed1/out_tptres_s1.txt | tail -1 | cut -c1-200
echo "=== tres_sham шапка:"; head -2 ~/experiments/2026-11-21_tres_sham/out_tres_sham_s0.txt | tail -1 | cut -c1-200
echo "=== наши процессы:"; ps -u levos -o pid,args | grep train_dir | grep -v grep | cut -c1-90' 2>>"$LOG" >>"$LOG"
        step5=1; log "5/5 ОБА ПРОГОНА ЗАПУЩЕНЫ — детали выше"
      else
        log "cpusmoke tptres не прошёл, повторю"; sleep 240
      fi
    else
      log "cpusmoke шама не прошёл, повторю"; sleep 240
    fi
  fi
  [ -n "$step5" ] && { log "цепочка завершена"; exit 0; }
  sleep 120
done
log "ЦЕПОЧКА НЕ ПРОШЛА ЗА 80 ПОПЫТОК — разобраться руками"
exit 1
