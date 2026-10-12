#!/bin/bash
# Harbor oracle x5 + nop for task #382828. Run from WSL; the repository root is taken from this
# script's location. Jobs land in ~/hawkes-runs/jobs, never inside the task folder.
set -u
R=$(cd "$(dirname "$(readlink -f "$0")")/../../../.." && pwd)
TASK=$R/tasks/task-382828
mkdir -p ~/hawkes-runs/bin && cd ~/hawkes-runs
REAL=$(command -v docker)
# Local shim: Harbor's preflight runs `docker info` with a hard 10 s timeout, which an overloaded
# Docker Desktop misses. The shim answers `info` from a real `docker info` allowed 120 s; every
# other docker command is passed straight to the real binary.
cat > ~/hawkes-runs/bin/docker <<SHIM
#!/bin/bash
if [ "\${1:-}" = "info" ] && [ \$# -eq 1 ]; then
  if [ -f /tmp/tf_docker_info.ok ] && [ \$(( \$(date +%s) - \$(stat -c %Y /tmp/tf_docker_info.ok) )) -lt 300 ]; then cat /tmp/tf_docker_info.ok; exit 0; fi
fi
exec $REAL "\$@"
SHIM
chmod +x ~/hawkes-runs/bin/docker
refresh() { timeout 120 $REAL info > /tmp/tf_docker_info.ok 2>/dev/null && echo "docker info refreshed" || { rm -f /tmp/tf_docker_info.ok; echo "docker info failed"; }; }
export PATH=~/hawkes-runs/bin:$PATH
# wsl.exe kills long silent commands: print a heartbeat while Harbor runs (stopped by PID)
( while true; do sleep 60; echo "... running $(date +%T)"; done ) & HB=$!
trap 'kill $HB 2>/dev/null' EXIT
echo "=== oracle x5 $(date)"; refresh; ~/.local/bin/harbor run -p "$TASK" -a oracle -k 5 -n 1 2>&1 | tail -25
echo "=== nop $(date)"; refresh; ~/.local/bin/harbor run -p "$TASK" -a nop 2>&1 | tail -25
echo "=== done $(date)"
ls -1t ~/hawkes-runs/jobs | head -3
