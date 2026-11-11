"""Runtime-gate fix for every verifier built from dev/shared/verifier_template (#393448 AR 2026-11-11, FAIL):
the poll loop checked the deadline only after proc.wait(timeout=WATCH_SEC) raised, so a run that ended inside the last
poll window (e.g. at 600.2 s) was graded. Now the wait never sleeps past the deadline, and the elapsed wall-clock time
is measured again when the process has ended: a run longer than CALL_TIMEOUT_SEC is rejected on every path.

Also adds two regression paths to tests/isolation_check.py where present: 'just_over' (valid output, exit 0 at
limit + 0.3 s: must be rejected) and 'just_under' (exit 0 at limit - 1 s: must be accepted).

usage: python dev/shared/patch_runtime_gate.py FILE_OR_TASK_DIR...
"""
import sys
from pathlib import Path

OLD = """            timed_out, exceeded = False, None
            try:
                while True:
                    try:
                        proc.wait(timeout=WATCH_SEC)
                        break
                    except subprocess.TimeoutExpired:
                        pass
                    if time.monotonic() - start >= CALL_TIMEOUT_SEC:
                        timed_out = True
                        break
                    exceeded = limits.check()
                    if exceeded:
                        break
            finally:
                _stop(proc)
        if timed_out:"""
NEW = """            timed_out, exceeded = False, None
            deadline = start + CALL_TIMEOUT_SEC
            try:
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        timed_out = True
                        break
                    try:
                        # never sleep past the deadline: a run that ends inside the last window is still timed
                        proc.wait(timeout=min(WATCH_SEC, remaining))
                        break
                    except subprocess.TimeoutExpired:
                        pass
                    exceeded = limits.check()
                    if exceeded:
                        break
            finally:
                _stop(proc)
            # the wall-clock time of the whole run, measured once the process has ended: a run that finished after
            # the limit (e.g. at 600.2 s) is a timeout even if it exited on its own with an output (#393448 AR)
            if not timed_out and time.monotonic() - start > CALL_TIMEOUT_SEC:
                timed_out = True
        if timed_out:"""

ISO_MODES_OLD = """if mode == "timeout":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    time.sleep(3600)
'''"""
ISO_MODES_NEW = """if mode == "timeout":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    time.sleep(3600)
if mode in ("just_over", "just_under"):
    json.dump(answer, open(a.output, "w"))
    # the verifier's limit is shortened to 20 s: end on our own 0.3 s after it, or 1 s before it
    time.sleep(max(0.0, (20.3 if mode == "just_over" else 19.0) - (time.time() - T0)))
'''"""
ISO_T0_OLD = "mode = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), \"mode.txt\")).read().strip()\n"
ISO_T0_NEW = ("T0 = time.time()\n"
              "mode = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), \"mode.txt\")).read().strip()\n")
ISO_LIST_OLD = """                              ("cpu_pinned", True), ("memory", False), ("disk", False),
                              ("disk_deleted", False)):"""
ISO_LIST_NEW = """                              ("cpu_pinned", True), ("memory", False), ("disk", False),
                              ("disk_deleted", False), ("just_over", False), ("just_under", True)):"""


def patch_state(p):
    s = p.read_text(encoding="utf-8")
    if NEW in s:
        return "already patched"
    if s.count(OLD) != 1:
        return "PATTERN NOT FOUND (patch by hand)"
    p.write_text(s.replace(OLD, NEW), encoding="utf-8", newline="\n")
    return "patched"


def patch_iso(p):
    s = p.read_text(encoding="utf-8")
    if '"just_over"' in s:
        return "already patched"
    if s.count(ISO_MODES_OLD) != 1 or s.count(ISO_T0_OLD) != 1 or s.count(ISO_LIST_OLD) != 1:
        return "PATTERN NOT FOUND (patch by hand)"
    s = s.replace(ISO_T0_OLD, ISO_T0_NEW).replace(ISO_MODES_OLD, ISO_MODES_NEW).replace(ISO_LIST_OLD, ISO_LIST_NEW)
    p.write_text(s, encoding="utf-8", newline="\n")
    return "patched"


for arg in sys.argv[1:]:
    a = Path(arg)
    targets = [a] if a.is_file() else [a / "tests" / "test_state.py", a / "tests" / "isolation_check.py"]
    for t in targets:
        if not t.is_file():
            continue
        print(f"{t}: {patch_iso(t) if t.name == 'isolation_check.py' else patch_state(t)}")
