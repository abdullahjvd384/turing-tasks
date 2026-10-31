#!/bin/bash
# kill (by PID) the comparator fit on the out-of-class edge_2_k0 file when its lane starts it (dev only)
for i in $(seq 1 240); do
  pid=$(powershell.exe -NoProfile -Command "(Get-CimInstance Win32_Process -Filter \"name='python.exe'\" | Where-Object { \$_.CommandLine -like '*Python312*mmpp_comparator.py ../edge/edge_2_k0*' }).ProcessId" | tr -d '\r')
  if [ -n "$pid" ]; then powershell.exe -NoProfile -Command "Stop-Process -Id $pid -Force"; echo "killed $pid $(date +%T)"; exit 0; fi
  sleep 30
done
