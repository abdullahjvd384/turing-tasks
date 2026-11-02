#!/bin/bash
# Report whether the other session's (#393545) heavy jobs still run. Usage: check_other.sh [HH:MM to wait until]
if [ -n "$1" ]; then
  now=$(date +%s); tgt=$(date -d "today $1" +%s); [ $tgt -gt $now ] && sleep $((tgt-now))
fi
echo "CHECK AT $(date '+%H:%M:%S')"
echo "-- docker containers:"; docker ps --format '{{.Image}} {{.Status}}' 2>&1
echo "-- WSL jobs (synapse/run_controls/test.sh/python):"
MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-24.04 -- bash -c "ps -eo pid,etime,pcpu,args | grep -E 'synapse|run_controls|test.sh|python|pytest' | grep -v grep | cut -c1-200"
echo "-- Windows python processes:"; tasklist | grep -i python
echo "-- CPU load:"; wmic cpu get loadpercentage | tr -d '\r' | grep -v '^$'
