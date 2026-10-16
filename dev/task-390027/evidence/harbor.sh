#!/bin/bash
# Harbor oracle x5 and nop on a copy of the task (inside WSL Ubuntu-24.04).
# usage: bash harbor.sh [k]      (k = number of oracle trials, default 5)
set -uo pipefail
K=${1:-5}
REPO=$(cd "$(dirname "$(readlink -f "$0")")/../../.." && pwd)   # repo root on any machine
mkdir -p ~/hawkes-runs/bin && cd ~/hawkes-runs
REAL=$(command -v docker)
# Harbor's preflight runs a bare `docker info` with a 10 s timeout, which Docker Desktop can miss.
# Answer the bare preflight call with a daemon ping; every other docker command goes to the real CLI.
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
rm -rf task-390027 && cp -r "$REPO/tasks/task-390027" task-390027
find task-390027 -name __pycache__ -prune -exec rm -rf {} +
echo "== oracle x$K"; ~/.local/bin/harbor run -p task-390027 -a oracle -k "$K" -n 1 2>&1 | tail -30
echo "== nop";        ~/.local/bin/harbor run -p task-390027 -a nop 2>&1 | tail -15
ls -t jobs | head -3
for j in $(ls -t jobs | head -2); do
  echo "== $j"; find "jobs/$j" -path "*verifier*" \( -name "reward.*" \) -exec sh -c 'echo "$1: $(cat "$1")"' _ {} \;
done
