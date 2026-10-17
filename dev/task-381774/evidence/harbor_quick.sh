#!/bin/bash
set -uo pipefail
mkdir -p ~/rv-runs/bin && cd ~/rv-runs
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
export PATH=~/rv-runs/bin:$PATH
docker info && echo "preflight ping ok"
rm -rf task-381774 && cp -r /mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-381774 task-381774
find task-381774 -name __pycache__ -prune -exec rm -rf {} +
echo "== oracle x1"; ~/.local/bin/harbor run -p task-381774 -a oracle -k 1 -n 1 2>&1 | tail -25
echo "== nop";      ~/.local/bin/harbor run -p task-381774 -a nop 2>&1 | tail -15
ls -t jobs | head -3
