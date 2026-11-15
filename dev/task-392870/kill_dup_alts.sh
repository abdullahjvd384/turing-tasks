#!/bin/bash
# After phase 1 (whose run_controls grades alt_ar / alt_mmpp live), stop the duplicate alternative runs of the driver.
cd "$(dirname "$0")"
until grep -q "controls done" docker_logs/driver.log 2>/dev/null; do sleep 20; done
for k in $(seq 1 400); do
  for pid in $(powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | ? { \$_.CommandLine -match 'run_controls.py' -and \$_.CommandLine -match 'alt_(ar|mmpp)' } | % { \$_.ProcessId }"); do
    taskkill //PID $pid //F //T > /dev/null 2>&1 && echo "$(date +%H:%M:%S) killed duplicate alt run $pid" >> docker_logs/driver.log
    sleep 3
    for c in $(MSYS_NO_PATHCONV=1 docker ps -a --format '{{.Names}}' | grep '^newsctl-alt'); do MSYS_NO_PATHCONV=1 docker rm -f $c > /dev/null; echo "removed $c" >> docker_logs/driver.log; done
  done
  grep -q "ALL DONE" docker_logs/driver.log && exit 0
  sleep 15
done
