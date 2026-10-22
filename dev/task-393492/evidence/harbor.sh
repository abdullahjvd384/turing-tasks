#!/bin/bash
set -uo pipefail
export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v '^/mnt/c' | paste -sd:)
mkdir -p ~/clinic-runs/bin && cd ~/clinic-runs
REAL=$(command -v docker)
cat > bin/docker <<WRAP
#!/bin/bash
if [ "\$#" -eq 1 ] && [ "\$1" = info ]; then
  curl -sf --max-time 8 --unix-socket /var/run/docker.sock http://localhost/_ping > /dev/null; exit \$?
fi
exec $REAL "\$@"
WRAP
chmod +x bin/docker
export PATH=~/clinic-runs/bin:$PATH
docker info && echo "preflight ping ok"
rm -rf task-393492 && cp -r /mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393492 task-393492
find task-393492 -name __pycache__ -prune -exec rm -rf {} +
echo "== oracle x1"; ~/.local/bin/harbor run -p task-393492 -a oracle -k 1 -n 1 2>&1 | tail -25
echo "== nop";      ~/.local/bin/harbor run -p task-393492 -a nop 2>&1 | tail -15
ls -t jobs | head -3
