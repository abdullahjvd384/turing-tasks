"""List fit outputs on hidden_3 / hidden_5 whose job started before the restage (cal/restage_time.txt):
start = file mtime - the job's duration from the queue logs. usage: python stale_check.py <dev_dir> [--move]"""
import re, sys, os, shutil
from pathlib import Path
dev = Path(sys.argv[1]); t0 = int((dev / "cal" / "restage_time.txt").read_text())
dur = {}
for q in (dev / "cal").glob("queue_*.log"):
    for line in q.read_text().splitlines():
        m = re.match(r"(\S+) k(\S+) (\S+) (\d+)s ok", line)
        if m:
            dur[f"{m[1]}_k{m[2]}_{m[3]}.json"] = int(m[4])
stale = []
for f in sorted((dev / "cal").glob("*_k[01]_hidden_[35].json")):
    start = f.stat().st_mtime - dur.get(f.name, 10**6)
    if start < t0:
        stale.append(f.name)
print("stale:", stale or "none")
if "--move" in sys.argv:
    for n in stale:
        shutil.move(str(dev / "cal" / n), str(dev / "cal" / "old_level35" / n))
