#!/bin/bash
# usage (inside WSL): bash harbor.sh    -> Harbor oracle x5 and nop on a copy of the task; the facts
# brief stands in for instruction.md while the author's instruction is not written yet.
set -uo pipefail
mkdir -p ~/hawkes-runs/bin && cd ~/hawkes-runs
REAL=$(command -v docker)
# Harbor's preflight runs a bare `docker info` with a 10 s timeout, which Docker Desktop can exceed;
# answer that one call with a daemon ping, pass every other docker command through unchanged.
cat > bin/docker <<WRAP
#!/bin/bash
if [ "\$#" -eq 1 ] && [ "\$1" = info ]; then
  curl -sf --max-time 8 --unix-socket /var/run/docker.sock http://localhost/_ping > /dev/null; exit \$?
fi
exec $REAL "\$@"
WRAP
chmod +x bin/docker
export PATH=~/hawkes-runs/bin:$PATH
docker info && echo "preflight ping ok"
REPO=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks
rm -rf ~/hawkes-runs/task-382828 && cp -r $REPO/tasks/task-382828 task-382828
if [ ! -s task-382828/instruction.md ]; then
  cp $REPO/dev/task-382828/evidence/blind_trials/brief_v1.md task-382828/instruction.md
  printf '\nYou have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.\n' >> task-382828/instruction.md
fi
find task-382828 -name __pycache__ -prune -exec rm -rf {} +
echo "== oracle x5"; ~/.local/bin/harbor run -p task-382828 -a oracle -k 5 -n 1 2>&1 | tail -25
echo "== nop";      ~/.local/bin/harbor run -p task-382828 -a nop 2>&1 | tail -15
ls -t jobs | head -3
