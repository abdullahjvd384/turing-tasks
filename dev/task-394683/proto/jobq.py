"""Run ref.py jobs '<dir> <sweeps> <mode> [alt]' with W workers; append RESULT json lines to OUT."""
import json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
PY = os.path.abspath("../../../.venv/Scripts/python.exe")
jobs, out, W = sys.argv[1], sys.argv[2], int(sys.argv[3])
def run(line):
    p = line.split(); env = dict(os.environ, OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
    if len(p) > 3 and p[3] == "alt": env["REF_START"] = "alt"
    r = subprocess.run([PY, p[4] if len(p) > 4 else "ref.py", p[0], p[1], p[2]], env=env, capture_output=True, text=True)
    res = [l for l in r.stdout.splitlines() if l.startswith("RESULT")]
    rec = json.loads(res[0][7:]) if res else dict(data=p[0], mode=p[2], err=r.stderr[-800:])
    rec["start"] = p[3] if len(p) > 3 else "def"
    with open(out, "a") as fh: fh.write(json.dumps(rec) + "\n")
    print(rec.get("data"), rec.get("mode"), rec["start"], rec.get("sec"), rec.get("errA"), rec.get("errR"), rec.get("errF"), flush=True)
lines = [l.strip() for l in open(jobs) if l.strip() and not l.startswith("#")]
with ThreadPoolExecutor(W) as ex: list(ex.map(run, lines))
