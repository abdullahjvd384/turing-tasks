# CPU-free check for task 393445 heavy runs.
# Samples every process's CPU time twice, 20 s apart. Prints FREE when total load is below 30 % of the
# machine and no single python / vmmem / docker process uses more than 25 % of one core; else BUSY.
# Lists the top consumers either way. Read-only: never stops anything.
$ncpu = (Get-CimInstance Win32_ComputerSystem).NumberOfLogicalProcessors
$a = @{}; Get-Process | ForEach-Object { if ($_.CPU -ne $null) { $a[$_.Id] = $_.CPU } }
Start-Sleep -Seconds 20
$rows = @()
Get-Process | ForEach-Object {
    if ($_.CPU -ne $null -and $a.ContainsKey($_.Id)) {
        $d = ($_.CPU - $a[$_.Id]) / 20.0
        if ($d -gt 0.02) { $rows += [pscustomobject]@{ Id = $_.Id; Name = $_.ProcessName; Cores = [math]::Round($d, 2) } }
    }
}
$total = ($rows | Measure-Object -Property Cores -Sum).Sum
if ($null -eq $total) { $total = 0 }
$heavy = $rows | Where-Object { $_.Cores -gt 0.25 -and $_.Name -match 'python|vmmem|docker|com.docker' }
$load = [math]::Round(100.0 * $total / $ncpu, 1)
if ($load -lt 30 -and -not $heavy) { "FREE load=$load% of $ncpu threads" } else { "BUSY load=$load% of $ncpu threads" }
$rows | Sort-Object Cores -Descending | Select-Object -First 8 | Format-Table -AutoSize | Out-String -Width 120
