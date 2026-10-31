#!/bin/bash
# kill (by PID, own processes only) every v3 control fit as soon as its lane starts it: the controls are replayed
# from their stored 400-sweep results instead (control_sem.CONTROLS pins those settings)
for i in $(seq 1 600); do
  for pid in $(powershell.exe -NoProfile -Command "(Get-CimInstance Win32_Process -Filter \"name='python.exe'\" | Where-Object { \$_.CommandLine -like '*ctl_wrap.py*main_v3*' }).ProcessId" | tr -d '\r'); do
    powershell.exe -NoProfile -Command "Stop-Process -Id $pid -Force" && echo "killed $pid $(date +%T)"
  done
  sleep 20
done
