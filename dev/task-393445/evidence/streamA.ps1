# Stream A: offline oracle -> five verifier runs on its artifact -> isolation check -> fault probes
Set-Location "C:\Users\Abdullah Javed\Desktop\Turing-tasks"
$env:MSYS_NO_PATHCONV = "1"; $env:PYTHONDONTWRITEBYTECODE = "1"; $env:PYTHONUTF8 = "1"
$py = ".venv\Scripts\python.exe"; $E = "dev/task-393445/evidence"
& $py "$E/offline_oracle.py" tasks/task-393445 "$E/oracle_artifact" "$E/offline_oracle.txt"
"oracle rc=$LASTEXITCODE $(Get-Date -Format HH:mm:ss)"
& $py "$E/verifier_runs.py" tasks/task-393445 "$E/oracle_artifact" "$E/determinism" run_1 run_2 run_3 run_4 run_5
"verifier_runs rc=$LASTEXITCODE $(Get-Date -Format HH:mm:ss)"
$cid = "hbriso-" + [guid]::NewGuid().ToString().Substring(0, 8)
docker create --name $cid --network none hbr393445-verifier:local python3 /tests/isolation_check.py | Out-Null
docker start -a $cid 2>&1 | Out-File -Encoding utf8 "$E/isolation_check.txt"
$iso = docker inspect -f '{{.State.ExitCode}}' $cid; docker rm -f $cid | Out-Null
"isolation exit=$iso $(Get-Date -Format HH:mm:ss)"
& $py "$E/probes.py" tasks/task-393445 "$E/fault_probes.txt"
"probes rc=$LASTEXITCODE $(Get-Date -Format HH:mm:ss)"
"STREAM A DONE"
