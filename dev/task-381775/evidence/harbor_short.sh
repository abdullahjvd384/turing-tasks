#!/bin/bash
# Harbor oracle x1 and nop (short re-check after the exit-status verifier change, 2026-10-15) on a copy of the task (inside WSL Ubuntu-24.04).
# usage: bash harbor.sh <instruction file to use>   (the author's instruction.md, or the facts brief)
set -uo pipefail
REPO=$(cd "$(dirname "$(readlink -f "$0")")/../../.." && pwd)   # repo root on any machine
mkdir -p ~/selpub-runs/bin && cd ~/selpub-runs
REAL=$(command -v docker)
# Harbor's preflight runs a bare `docker info` with a 10 s timeout; on this machine `docker info`
# takes 23-28 s (it probes the Docker Desktop CLI plugins). Answer the bare preflight call with a
# daemon ping instead; every other docker command goes to the real CLI unchanged.
cat > bin/docker <<WRAP
#!/bin/bash
if [ "\$#" -eq 1 ] && [ "\$1" = info ]; then
  curl -sf --max-time 8 --unix-socket /var/run/docker.sock http://localhost/_ping > /dev/null; exit \$?
fi
exec $REAL "\$@"
WRAP
chmod +x bin/docker
export PATH=~/selpub-runs/bin:$PATH
docker info && echo "preflight ping ok"
rm -rf task-381775 && cp -r $REPO/tasks/task-381775 task-381775
if [ -n "${1:-}" ]; then
  cp "$1" task-381775/instruction.md
  grep -q "^You have 18000 seconds" task-381775/instruction.md || printf '\nYou have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.\n' >> task-381775/instruction.md
fi
find task-381775 -name __pycache__ -prune -exec rm -rf {} +
echo "== oracle x1"; ~/.local/bin/harbor run -p task-381775 -a oracle -k 1 -n 1 2>&1 | tail -25
echo "== nop";      ~/.local/bin/harbor run -p task-381775 -a nop 2>&1 | tail -15
ls -t jobs | head -3
