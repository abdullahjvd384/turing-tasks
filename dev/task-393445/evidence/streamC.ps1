# Stream C: the two correct alternatives, run live -> alternatives_results.json
Set-Location "C:\Users\Abdullah Javed\Desktop\Turing-tasks"
$env:MSYS_NO_PATHCONV = "1"; $env:PYTHONDONTWRITEBYTECODE = "1"; $env:PYTHONUTF8 = "1"; $env:SKIP_BUILD = "1"
$env:CONTROLS_OUT = "alternatives_results.json"
$py = ".venv\Scripts\python.exe"; $E = "dev/task-393445/evidence"
& $py "$E/run_controls.py" tasks/task-393445 independent exact_variant
"alternatives rc=$LASTEXITCODE $(Get-Date -Format HH:mm:ss)"
"STREAM C DONE"
