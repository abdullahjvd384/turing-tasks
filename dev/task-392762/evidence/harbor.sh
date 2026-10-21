#!/bin/bash
# Harbor oracle x1 and nop on the task folder as uploaded (inside WSL Ubuntu-24.04; run from ~/stops-runs so
# jobs/ never lands in the task folder). Copy of dev/task-393445/evidence/harbor.sh with this task's paths.
set -uo pipefail
EV=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
TASK=$(cd "$EV/../../../tasks/task-392762" && pwd)
mkdir -p ~/stops-runs/bin && cd ~/stops-runs
REAL=$(command -v docker)
# Harbor's preflight runs a bare `docker info` with a 10 s timeout; Docker Desktop answers it in 20-30 s here.
# Answer the bare preflight call with a daemon ping; every other docker command goes to the real CLI.
cat > bin/docker <<WRAP
#!/bin/bash
if [ "\$#" -eq 1 ] && [ "\$1" = info ]; then
  curl -sf --max-time 8 --unix-socket /var/run/docker.sock http://localhost/_ping > /dev/null; exit \$?
fi
exec $REAL "\$@"
WRAP
chmod +x bin/docker
export PATH=~/stops-runs/bin:$PATH
docker info && echo "preflight ping ok"
rm -rf task-392762 && cp -r "$TASK" task-392762
find task-392762 -name __pycache__ -prune -exec rm -rf {} +
echo "== oracle x1"; ~/.local/bin/harbor run -p task-392762 -a oracle -k 1 -n 1 2>&1 | tail -25
echo "== nop";      ~/.local/bin/harbor run -p task-392762 -a nop 2>&1 | tail -15
ls -t jobs | head -3
