# Is the other session's heavy job still running? Lists python processes not started from this task's
# scripts, and the CPU load. The other session's jobs on 2026-10-21: calibrate.py (PIDs 10828, 16396) and
# profile2.py (PIDs 11256, 8524) with their multiprocessing workers.
$procs = Get-CimInstance Win32_Process -Filter "Name like 'python%'" |
  Where-Object { $_.CommandLine -notmatch 'task-393545|run_calibration|profile_moments|screen.py|run_controls' }
"python processes not from task 393545: $($procs.Count)"
$procs | Select-Object ProcessId, CreationDate, @{n='cmd';e={$_.CommandLine.Substring(0,[Math]::Min(110,$_.CommandLine.Length))}} | Format-Table -AutoSize | Out-String -Width 220
$load = (1..3 | ForEach-Object { (Get-CimInstance Win32_Processor).LoadPercentage; Start-Sleep -Seconds 2 } | Measure-Object -Average).Average
"CPU load (avg of 3 samples): $load %"
