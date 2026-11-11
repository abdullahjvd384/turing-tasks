#!/bin/bash
export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v '^/mnt/c' | paste -sd:)
docker run --rm --network none common390027-verifier:local python3 -c '
import os, time, subprocess, sys
os.sched_setaffinity(0, {0, 1})
busy = "import time\nt=time.time()\nwhile time.time()-t<10: pass"
t0 = time.monotonic(); c0 = os.times()
ps = [subprocess.Popen([sys.executable, "-c", busy]) for _ in range(4)]
[p.wait() for p in ps]
t1 = time.monotonic(); c1 = os.times()
cpu = (c1.children_user - c0.children_user) + (c1.children_system - c0.children_system)
print(f"wall {t1-t0:.2f} s, children CPU {cpu:.2f} s, ratio {cpu/(t1-t0):.3f} (pinned to 2 CPUs; expect <= 2)")
print("clock ticks", os.sysconf("SC_CLK_TCK"))'
