# Run before starting any Docker/WSL job on this laptop (CLAUDE.md "WSL CreateVm/ERROR_TIMEOUT").
# Refuses (exit 1) when free RAM is below 1500 MB or the CPU load is above 70 %, and names the heavy processes.
$os = Get-CimInstance Win32_OperatingSystem
$free = [math]::Round($os.FreePhysicalMemory / 1024)
$load = (Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average).Average
"free RAM: $free MB, CPU load: $load %"
$heavy = Get-CimInstance Win32_Process | Where-Object { $_.Name -like 'python*' } |
    ForEach-Object { "  python pid $($_.ProcessId): $($_.CommandLine.Substring([Math]::Max(0, $_.CommandLine.Length - 70)))" }
if ($heavy) { "local python processes (stop the CPU-heavy ones BY PID before starting Docker work):"; $heavy }
if ($free -lt 1500 -or $load -gt 70) { "NOT READY: free RAM >= 1500 MB and CPU load <= 70 % are needed before Docker/WSL starts"; exit 1 }
"READY"
