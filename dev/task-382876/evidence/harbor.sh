#!/bin/bash
set -uo pipefail
mkdir -p ~/inc-runs/bin && cd ~/inc-runs
REAL=$(command -v docker)
# Harbor's preflight runs a bare `docker info` with a 10 s timeout; on this machine `docker info`
# takes 23-28 s (it probes 15 Docker Desktop CLI plugins). Answer the bare preflight call with a
# daemon ping instead; every other docker command goes to the real CLI unchanged.
cat > bin/docker <<WRAP
#!/bin/bash
if [ "\$#" -eq 1 ] && [ "\$1" = info ]; then
  curl -sf --max-time 8 --unix-socket /var/run/docker.sock http://localhost/_ping > /dev/null; exit \$?
fi
exec $REAL "\$@"
WRAP
chmod +x bin/docker
export PATH=~/inc-runs/bin:$PATH
docker info && echo "preflight ping ok"
rm -rf task-382876 && cp -r /mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-382876 task-382876
cp /mnt/c/Users/abdul/inc_trials/brief.md task-382876/instruction.md
printf '\nYou have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.\n' >> task-382876/instruction.md
find task-382876 -name __pycache__ -prune -exec rm -rf {} +
echo "== oracle x5"; ~/.local/bin/harbor run -p task-382876 -a oracle -k 5 -n 1 2>&1 | tail -25
echo "== nop";      ~/.local/bin/harbor run -p task-382876 -a nop 2>&1 | tail -15
ls -t jobs | head -3
