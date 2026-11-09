#!/usr/bin/env bash
# Is the other session's heavy work still running? Prints the evidence and a final verdict line
# (BUSY / FREE). Checks: running Docker containers, python/pytest/harbor/docker-run processes on Windows and in
# WSL Ubuntu-24.04, and the Windows CPU load averaged over a few samples. Our own probe PIDs
# (results/pids.txt) are excluded.
cd "$(dirname "$0")"
own=""
[ -f results/pids.txt ] && own=$(awk '{print $2}' results/pids.txt | tr '\n' ' ')
echo "time: $(date '+%Y-%m-%d %H:%M:%S')"
busy=0

ctr=$(docker ps --format '{{.ID}} {{.Image}} {{.Status}} {{.Names}}' 2>/dev/null)
echo "docker containers:"; echo "${ctr:-  (none)}" | sed 's/^/  /'
[ -n "$ctr" ] && busy=1

win=$(powershell.exe -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { \$_.Name -match '^(python|pythonw|pytest|harbor)' } | ForEach-Object { '{0} {1}' -f \$_.ProcessId, \$_.CommandLine }" 2>/dev/null | tr -d '\r')
win_other=""
while IFS= read -r line; do
  [ -z "$line" ] && continue
  pid=${line%% *}
  case " $own " in *" $pid "*) continue;; esac
  win_other+="$line"$'\n'
done <<< "$win"
echo "windows python processes (not ours):"; echo "${win_other:-  (none)}" | sed 's/^/  /' | cut -c1-220
[ -n "$win_other" ] && busy=1

wsl_p=$(MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-24.04 -- bash -c "ps -eo pid,pcpu,etime,args | grep -E 'python|pytest|harbor|docker run' | grep -v -E 'grep|unattended-upgrade'" 2>/dev/null | tr -d '\r')
echo "wsl processes:"; echo "${wsl_p:-  (none)}" | sed 's/^/  /' | cut -c1-220
[ -n "$wsl_p" ] && busy=1

load=$(powershell.exe -NoProfile -Command "\$s=0; 1..5 | ForEach-Object { \$s += (Get-CimInstance Win32_Processor | Measure-Object LoadPercentage -Average).Average; Start-Sleep 2 }; [int](\$s/5)" 2>/dev/null | tr -d '\r')
echo "cpu load (avg of 5 samples, %): $load"
[ -n "$load" ] && [ "$load" -ge 40 ] && busy=1

if [ $busy -eq 1 ]; then echo "VERDICT: BUSY"; else echo "VERDICT: FREE"; fi
