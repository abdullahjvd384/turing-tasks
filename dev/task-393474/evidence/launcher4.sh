#!/bin/bash
cd "$(dirname "$0")"
nfits() { powershell.exe -NoProfile -Command "(Get-CimInstance Win32_Process -Filter \"name='python.exe'\" | Where-Object { \$_.CommandLine -like '*Python312*run_method*' }).Count" | tr -d '\r'; }
sleep 120
while [ "$(nfits)" -ge 4 ]; do sleep 30; done
./runq.sh lane4.txt main4.jsonl 1 > /dev/null 2>&1
echo "lane4 done $(date +%T)"
