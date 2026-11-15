#!/bin/bash
# Wait until the CPU cores are free for the #380007 heavy jobs (author, 2026-11-14: "most probably cpu cores will get
# free at 12:05 am; if not keep checking again automatically after 10 mins").
# Free = no container of the #392762 session (names anticctl-* / anticprobe-* / anticoracle-*) is running AND the
# Windows CPU load is below 35 % in three readings one minute apart. First check at 00:05, then every 10 minutes;
# gives up after 8 hours (exit 2). Exit 0 = free.
LOG="$(dirname "$0")/wait_for_cores.log"
load() { powershell -NoProfile -Command "(Get-CimInstance Win32_Processor).LoadPercentage" 2>/dev/null | tr -d '\r '; }
others() { docker ps --format '{{.Names}}' 2>/dev/null | grep -c '^antic'; }
target=$(date -d "00:05" +%s)
now=$(date +%s)
[ "$target" -lt "$now" ] && [ $(( now - target )) -gt 43200 ] && target=$(( target + 86400 ))   # 00:05 of the next day
[ "$target" -gt "$now" ] && { echo "$(date '+%F %T') waiting until $(date -d @"$target" '+%F %T')" >> "$LOG"; sleep $(( target - now )); }
deadline=$(( $(date +%s) + 8 * 3600 ))
while :; do
  n=$(others); busy=0
  if [ "${n:-0}" -eq 0 ]; then
    for k in 1 2 3; do
      l=$(load); echo "$(date '+%F %T') load=${l}% containers=0" >> "$LOG"
      [ "${l:-100}" -ge 35 ] && { busy=1; break; }
      [ "$k" -lt 3 ] && sleep 60
    done
  else
    busy=1; echo "$(date '+%F %T') busy: $n #392762 container(s) running, load=$(load)%" >> "$LOG"
  fi
  if [ "$busy" -eq 0 ]; then echo "$(date '+%F %T') FREE" | tee -a "$LOG"; exit 0; fi
  if [ "$(date +%s)" -ge "$deadline" ]; then echo "$(date '+%F %T') still busy after 8 h, giving up" | tee -a "$LOG"; exit 2; fi
  sleep 600
done
