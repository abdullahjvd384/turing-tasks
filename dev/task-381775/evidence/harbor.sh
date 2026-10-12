#!/bin/bash
# Harbor oracle x5 + nop on a scratch copy of the task (inside WSL Ubuntu-24.04).
# usage: bash harbor.sh <stand-in instruction file, used only if the task has no instruction.md yet>
set -uo pipefail
REPO=$(cd "$(dirname "$0")/../../.." && pwd)
mkdir -p ~/ps-runs/bin && cd ~/ps-runs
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
export PATH=~/ps-runs/bin:$PATH
docker info && echo "preflight ping ok"
rm -rf task-381775 && cp -r "$REPO/tasks/task-381775" task-381775
if [ ! -f task-381775/instruction.md ]; then
  cp "$1" task-381775/instruction.md
  printf '\nYou have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.\n' >> task-381775/instruction.md
fi
find task-381775 -name __pycache__ -prune -exec rm -rf {} +
echo "== oracle x5"; ~/.local/bin/harbor run -p task-381775 -a oracle -k 5 -n 1 2>&1 | tail -25
echo "== nop";      ~/.local/bin/harbor run -p task-381775 -a nop 2>&1 | tail -15
ls -t jobs | head -3
