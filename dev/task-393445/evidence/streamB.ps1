# Stream B: every control except the two live alternatives -> control_results.json
Set-Location "C:\Users\Abdullah Javed\Desktop\Turing-tasks"
$env:MSYS_NO_PATHCONV = "1"; $env:PYTHONDONTWRITEBYTECODE = "1"; $env:PYTHONUTF8 = "1"; $env:SKIP_BUILD = "1"
$py = ".venv\Scripts\python.exe"; $E = "dev/task-393445/evidence"
$names = & $py -c "import sys; sys.argv=['x','tasks/task-393445']; sys.path.insert(0,'$E'); import run_controls as R; print(' '.join(n for n in R.EXPECT if n not in R.LIVE))"
"controls: $names"
& $py "$E/run_controls.py" tasks/task-393445 $names.Split(" ")
"controls rc=$LASTEXITCODE $(Get-Date -Format HH:mm:ss)"
"STREAM B DONE"
