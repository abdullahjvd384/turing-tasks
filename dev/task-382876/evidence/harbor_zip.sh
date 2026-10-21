#!/bin/bash
# Harbor oracle x1 + nop on the EXACT contents of uploads/task-382876.zip (as the platform receives it).
set -uo pipefail
mkdir -p ~/inc-runs/bin && cd ~/inc-runs
REAL=$(command -v docker)
cat > bin/docker <<WRAP
#!/bin/bash
if [ "\$#" -eq 1 ] && [ "\$1" = info ]; then
  curl -sf --max-time 8 --unix-socket /var/run/docker.sock http://localhost/_ping > /dev/null; exit \$?
fi
exec $REAL "\$@"
WRAP
chmod +x bin/docker
export PATH=~/inc-runs/bin:$PATH
rm -rf zipcheck && mkdir -p zipcheck/task-382876 && cd zipcheck
python3 -c "import zipfile; zipfile.ZipFile('/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/uploads/task-382876.zip').extractall('task-382876')"
ls task-382876
~/.local/bin/harbor --version 2>/dev/null
echo "== oracle"; ~/.local/bin/harbor run -p task-382876 -a oracle 2>&1 | tail -22
echo "== nop";    ~/.local/bin/harbor run -p task-382876 -a nop 2>&1 | tail -12
J=$(ls -td jobs/* | sed -n 2p); echo "oracle job: $J"
find "$J" -name "result.json" -path "*trial*" -o -name "exception*" 2>/dev/null | head
