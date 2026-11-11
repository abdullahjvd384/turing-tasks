# Waits until at most one verifier container of any session is running (CLAUDE.md: two at a time in total).
while ($true) {
  $n = (docker ps --format '{{.Names}}' | Where-Object { $_ -notmatch 'buildkit' } | Measure-Object).Count
  if ($n -le 1) { "slots free: running=$n at $(Get-Date -Format HH:mm:ss)"; break }
  Start-Sleep -Seconds 30
}
