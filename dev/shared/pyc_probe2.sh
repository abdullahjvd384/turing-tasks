# Bytecode/Numba-cache probe of an agent image, including the routes that bypass PYTHONDONTWRITEBYTECODE
# (sys.dont_write_bytecode = False, compileall, py_compile). Usage: bash pyc_probe2.sh <task dir (WSL path)>
set -e
T=${1:?usage: pyc_probe2.sh <task dir (WSL path)>}
docker info >/dev/null 2>&1 || docker info >/dev/null
docker build -q -t probe-env-new $T/environment >/dev/null
PROBE='cp /solution/estimate.py /root/estimator/estimate.py
printf "import numba\n@numba.njit(cache=True)\ndef f(x):\n    return x+1\n" > /root/estimator/helper.py
cd /root/estimator && python3 -c "import estimate, helper; helper.f(1)"
cd /tmp && python3 -c "import sys; sys.dont_write_bytecode = False; sys.path.insert(0, \"/root/estimator\"); import estimate, helper"
python3 -m compileall -q /root/estimator
python3 -m py_compile /root/estimator/estimate.py
echo "files under /root/estimator:"; find /root/estimator -type f | sort
echo "bytecode under /tmp/pycache:"; find /tmp/pycache -name "*.pyc" | grep -c . || true'
docker run --rm --network none -v $T/solution:/solution:ro probe-env-new bash -c "$PROBE"
