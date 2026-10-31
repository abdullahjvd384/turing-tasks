#!/bin/bash
# start lanes 1..3 one by one whenever fewer than 4 fit processes are running
cd "$(dirname "$0")"
nfits() { powershell.exe -NoProfile -Command "(Get-CimInstance Win32_Process -Filter \"name='python.exe'\" | Where-Object { \$_.CommandLine -like '*Python312*run_method*' }).Count" | tr -d '\r'; }
for k in 1 2 3; do
  while [ "$(nfits)" -ge 4 ]; do sleep 30; done
  (./runq.sh lane$k.txt main$k.jsonl 1 > /dev/null 2>&1 &)
  echo "lane$k started $(date +%T)"
  sleep 60
done
