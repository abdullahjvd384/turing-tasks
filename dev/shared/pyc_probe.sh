set -e
T=${1:?usage: pyc_probe.sh <task dir (WSL path)> <dir holding the OLD environment Dockerfile + data>}
OLD=${2:?}
docker info >/dev/null 2>&1 || docker info >/dev/null
docker build -q -t probe-env-old $OLD
docker build -q -t probe-env-new $T/environment
PROBE='cp /solution/estimate.py /root/estimator/estimate.py
printf "import numba\n@numba.njit(cache=True)\ndef f(x):\n    return x+1\n" > /root/estimator/helper.py
cd /root/estimator && python3 -c "import estimate, helper; helper.f(1)"
cd /tmp && python3 -c "import sys; sys.path.insert(0,\"/root/estimator\"); import estimate"
echo "files under /root/estimator:"; find /root/estimator -type f | sort'
for img in probe-env-old probe-env-new; do
  echo "== $img"; docker run --rm --network none -v $T/solution:/solution:ro $img bash -c "$PROBE"
done
