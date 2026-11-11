"""Run shell jobs from a text file (one per line) with N workers; a job whose output exists is skipped.

usage: python run_jobs.py JOBS.txt N
line format: OUTPUT_FILE<TAB>command
"""
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def one(line):
    out, cmd = line.split("\t", 1)
    if Path(out).exists():
        return out, "skip", 0.0
    t = time.time()
    r = subprocess.run(["bash", "-c", cmd])
    return out, r.returncode, round(time.time() - t, 1)


if __name__ == "__main__":
    lines = [l.rstrip("\n") for l in open(sys.argv[1], encoding="utf-8") if l.strip() and not l.startswith("#")]
    with ThreadPoolExecutor(int(sys.argv[2])) as ex:
        for out, rc, secs in ex.map(one, lines):
            print(out, rc, secs, flush=True)
