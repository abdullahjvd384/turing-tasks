"""Port the exact CPU-limit enforcement into a task's verifier (and its isolation check).

Defect (Pass@1 Reward Validation auto review of #390027, 2026-11-11, Test Accuracy FAIL): the CPU watchdog of
dev/shared/verifier_template/test_state.py compared the CPU time charged to the runner's processes with
CPU_LIMIT x wall-clock + 0.5 s per 5-s window. CPU-time accounting is not exact: on a virtualised host (this
laptop's Docker Desktop VM) four busy processes pinned to two CPUs were charged 2.097 CPUs, so the watchdog
stopped a COMPLIANT program (isolation path cpu_pinned: "11.5 s of CPU time in 5.5 s wall-clock") and a valid
two-CPU estimator could receive reward 0. The judge: "a valid CPU-bound two-CPU estimator can receive reward 0
on the validated host. This is a false-negative path".

Fix (exact, cannot fire on a compliant program):
  1. The limit is enforced by what the kernel allows: _sandbox pins every runner process to PINNED_CPUS
     (CPU_LIMIT CPUs, inherited by every thread and child); the watchdog reads the allowed CPU set of EVERY
     thread of every runner process (/proc/<pid>/task/<tid>/status, Cpus_allowed_list) and stops the run
     as soon as one is not a subset of PINNED_CPUS (a program that widens its own affinity). Sampled every
     WATCH_SEC: a thread widened for any noticeable share of a run is seen.
  2. CPU time stays as a backstop only, with an accounting margin (CPU_ACCOUNTING_MARGIN = 1.25): a program
     confined to CPU_LIMIT CPUs cannot reach CPU_LIMIT x 1.25 x wall-clock (the measured skew was 4.9 %),
     while one running on more CPUs (or toggling its affinity) exceeds it.
  3. isolation_check.py gains cpu_pinned_long (four busy processes pinned to two CPUs for 15 s: must PASS,
     with output) and cpu_thread_widen (one thread widens its own affinity: must be stopped).

usage: python cpu_watchdog_fix.py <tests/test_state.py> [<solution/evidence/isolation_check.py>]
Idempotent; exits 1 if a file does not have the expected template text (port by hand then).
"""
import sys
from pathlib import Path

MARK = "Cpus_allowed_list"


def fix_test_state(p):
    s = p.read_text(encoding="utf-8")
    if MARK in s:
        print(f"{p}: already fixed")
        return True
    rep = [
        ("CPU_WINDOW_SEC = 5.0     # CPU time over any 5-s window may not exceed CPU_LIMIT x 5 s + CPU_SLACK_SEC\n"
         "CPU_SLACK_SEC = 0.5\n",
         "CPU_WINDOW_SEC = 5.0     # backstop: CPU time over any 5-s window may not exceed\n"
         "CPU_SLACK_SEC = 0.5      # CPU_LIMIT x CPU_ACCOUNTING_MARGIN x the window + CPU_SLACK_SEC\n"
         "CPU_ACCOUNTING_MARGIN = 1.25   # CPU-time accounting is not exact (2.097 charged CPUs for a load pinned\n"
         "                               # to 2 on a virtualised host): the backstop must never fire on a pinned run\n"
         "# The CPUs every runner process is pinned to (_sandbox); the watchdog checks the allowed CPU set of every\n"
         "# runner thread against it, which is exact (_Limits.check).\n"
         "PINNED_CPUS = (frozenset(sorted(os.sched_getaffinity(0))[:CPU_LIMIT]) if hasattr(os, \"sched_getaffinity\")\n"
         "               else frozenset())\n"),
        ("    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:CPU_LIMIT])\n",
         "    os.sched_setaffinity(0, PINNED_CPUS)\n"),
        ("    CPU: the CPU time (user + system, /proc/<pid>/stat) of all runner processes together may, over any\n"
         "    window of CPU_WINDOW_SEC, exceed CPU_LIMIT x the window by at most CPU_SLACK_SEC: the program may\n"
         "    keep at most CPU_LIMIT CPUs busy (_sandbox pins it to CPU_LIMIT CPUs; this also stops a program\n"
         "    that widens its own affinity).",
         "    CPU: _sandbox pins the program to the CPU_LIMIT CPUs of PINNED_CPUS (inherited by every thread and\n"
         "    child), so it cannot use more; every check reads the allowed CPU set of every thread of every runner\n"
         "    process and stops the run if one is not a subset of PINNED_CPUS (the program widened its own\n"
         "    affinity). This is exact: a compliant program is never stopped, whatever the CPU-time accounting of\n"
         "    the host. Backstop: the CPU time (user + system, /proc/<pid>/stat) of all runner processes over any\n"
         "    window of CPU_WINDOW_SEC may not exceed CPU_LIMIT x CPU_ACCOUNTING_MARGIN x the window +\n"
         "    CPU_SLACK_SEC, which a program confined to CPU_LIMIT CPUs cannot reach."),
        ("                self.first.setdefault(key, used)\n"
         "                self.cpu[key] = max(self.cpu.get(key, 0.0), used)\n"
         "            except (OSError, IndexError, ValueError):\n"
         "                pass\n",
         "                self.first.setdefault(key, used)\n"
         "                self.cpu[key] = max(self.cpu.get(key, 0.0), used)\n"
         "            except (OSError, IndexError, ValueError):\n"
         "                continue\n"
         "            widened = _widened_thread(pid)\n"
         "            if widened:\n"
         "                return (f\"used more than {CPU_LIMIT} CPUs (thread {widened[0]} of process {pid} widened \"\n"
         "                        f\"its CPU affinity to CPUs {sorted(widened[1])}; allowed {sorted(PINNED_CPUS)})\")\n"),
        ("        if now - t0 >= CPU_WINDOW_SEC and total - c0 > CPU_LIMIT * (now - t0) + CPU_SLACK_SEC:\n",
         "        if (now - t0 >= CPU_WINDOW_SEC\n"
         "                and total - c0 > CPU_LIMIT * CPU_ACCOUNTING_MARGIN * (now - t0) + CPU_SLACK_SEC):\n"),
        ("class _Limits:\n",
         "def _cpu_list(text):\n"
         "    \"\"\"'0-1,4' -> {0, 1, 4} (the format of Cpus_allowed_list in /proc/.../status).\"\"\"\n"
         "    out = set()\n"
         "    for part in text.strip().split(\",\"):\n"
         "        if part:\n"
         "            lo, _, hi = part.partition(\"-\")\n"
         "            out.update(range(int(lo), int(hi or lo) + 1))\n"
         "    return out\n"
         "\n"
         "\n"
         "def _widened_thread(pid):\n"
         "    \"\"\"(thread id, allowed CPUs) of the first LIVE thread of process pid whose allowed CPU set is not a\n"
         "    subset of PINNED_CPUS, or None. Dead threads (state Z or X: exited, not yet reaped; they keep their\n"
         "    last affinity but never run again) and threads that end while they are read are skipped.\"\"\"\n"
         "    try:\n"
         "        tids = os.listdir(f\"/proc/{pid}/task\")\n"
         "    except OSError:\n"
         "        return None\n"
         "    for tid in tids:\n"
         "        try:\n"
         "            with open(f\"/proc/{pid}/task/{tid}/status\") as fh:\n"
         "                for line in fh:\n"
         "                    if line.startswith(\"State:\") and line.split()[1] in (\"Z\", \"X\"):\n"
         "                        break\n"
         "                    if line.startswith(\"Cpus_allowed_list:\"):\n"
         "                        allowed = _cpu_list(line.split(\":\", 1)[1])\n"
         "                        if not allowed <= PINNED_CPUS:\n"
         "                            return tid, allowed\n"
         "                        break\n"
         "        except (OSError, ValueError):\n"
         "            continue\n"
         "    return None\n"
         "\n"
         "\n"
         "class _Limits:\n"),
    ]
    for old, new in rep:
        if s.count(old) != 1:
            print(f"{p}: template text not found exactly once:\n{old[:120]}")
            return False
        s = s.replace(old, new)
    p.write_text(s, encoding="utf-8", newline="\n")
    print(f"{p}: fixed")
    return True


def fix_isolation(p):
    s = p.read_text(encoding="utf-8")
    if "cpu_thread_widen" in s:
        print(f"{p}: already fixed")
        return True
    rep = [
        ('if mode in ("cpu_widen", "cpu_pinned"):\n'
         '    sec = 15 if mode == "cpu_widen" else 8\n',
         'if mode == "cpu_thread_widen":                  # one thread widens its own affinity (Linux: per thread)\n'
         '    import threading\n'
         '    def spin():\n'
         '        os.sched_setaffinity(0, range(os.cpu_count()))\n'
         '        t = time.time()\n'
         '        while time.time() - t < 15:\n'
         '            pass\n'
         '    th = threading.Thread(target=spin); th.start(); th.join()\n'
         'if mode in ("cpu_widen", "cpu_pinned", "cpu_pinned_long"):\n'
         '    sec = {"cpu_widen": 15, "cpu_pinned": 8, "cpu_pinned_long": 15}[mode]\n'),
        ('("cpu_pinned", True), ',
         '("cpu_pinned", True), ("cpu_pinned_long", True), ("cpu_thread_widen", False), '),
        # both new paths write a valid answer, so "no output" can only mean the watchdog stopped the run
        ('if mode in ("cpu_widen", "cpu_pinned", "memory", "disk", "disk_deleted"):\n',
         'if mode in ("cpu_widen", "cpu_pinned", "cpu_pinned_long", "cpu_thread_widen", "memory", "disk", "disk_deleted"):\n'),
    ]
    for old, new in rep:
        if s.count(old) != 1:
            print(f"{p}: template text not found exactly once:\n{old[:120]}")
            return False
        s = s.replace(old, new)
    p.write_text(s, encoding="utf-8", newline="\n")
    print(f"{p}: fixed")
    return True


if __name__ == "__main__":
    ok = fix_test_state(Path(sys.argv[1]))
    if len(sys.argv) > 2:
        ok &= fix_isolation(Path(sys.argv[2]))
    sys.exit(0 if ok else 1)
