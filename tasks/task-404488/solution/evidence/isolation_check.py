"""Exit-path isolation check for tests/test_state.py of #404488 (run as root inside the verifier image).

usage: inside the verifier image, without a container CPU limit, with this file copied to /check:
                       python3 /check/isolation_check.py
       (probes.py isolation does this with docker create / cp / start; ISO_CPUSET may give it >= 3 CPUs)

Calls the verifier's own _run() on hidden_1 once per exit path, with the time limit shortened to
20 s and the memory and disk limits to 200 MB and 100 MB (run without a container CPU limit, so that
more than two CPUs are available), using a probe program that before exiting leaves state everywhere it can: files directly
under /tmp, /var/tmp and /dev/shm and next to its working directory, a System V shared-memory
segment, a child in its own process group that ignores SIGTERM, and a detached (setsid) process.
Zombies (killed processes not yet reaped by the container's PID 1) are dead and only counted.
After every call it audits the whole container: no process of the runner account, no file owned
by it anywhere, no IPC object owned by it, and only the 'ok', 'cpu_pinned' and 'cpu_pinned_long' paths may
yield output.
Resource paths: cpu_widen widens its own CPU affinity and keeps four processes busy (must be stopped
for using more than two CPUs); cpu_thread_widen widens the affinity of one thread only and keeps it busy
(must be stopped); cpu_pinned (8 s) and cpu_pinned_long (15 s) keep four processes busy without widening
(stay on two CPUs: must pass); memory holds 300 MB; disk stores 2 x 60 MB under /tmp; disk_deleted holds 2 x 60 MB
in files it has deleted (each must be stopped). Exit-observation paths, with the watch interval set to
30 s (longer than the 20-s limit) so that only the final check after the exit can catch them: late_exit
writes a valid output and exits 0 after 22 s (must be refused: over the time limit); late_disk stores
2 x 60 MB under /tmp and exits 0 at once (must be refused: over the disk limit at exit). Prints one line per path and exits non-zero if any
audit fails. Finally runs the verifier's own test_run_limits probe (LIMITS_PROBE) through _probe.
"""
import json
import os
import pwd
import sys

sys.path.insert(0, "/tests")
import test_state as T  # noqa: E402

T.CALL_TIMEOUT_SEC = 20
T.MEMORY_LIMIT_MB = 200
T.DISK_LIMIT_MB = 100

PROBE = r'''
import argparse, ctypes, json, os, signal, subprocess, sys, time
ap = argparse.ArgumentParser(); ap.add_argument("--data-dir"); ap.add_argument("--output")
a = ap.parse_args()
mode = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "mode.txt")).read().strip()
for p in ("/tmp/probe_fixed", "/var/tmp/probe_fixed", "/dev/shm/probe_fixed",
          os.path.join(os.path.dirname(os.getcwd()), "probe_sibling")):
    try:
        open(p, "w").write("x")
    except OSError:
        pass
os.makedirs("/tmp/probe_dir/sub", exist_ok=True); open("/tmp/probe_dir/sub/f", "w").write("x")
os.symlink("/etc/passwd", "/tmp/probe_link")
ctypes.CDLL(None).shmget(0x50524F42, 4096, 0o1000 | 0o600)
sleeper = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(3600)"
subprocess.Popen([sys.executable, "-c", sleeper])                          # same process group
subprocess.Popen([sys.executable, "-c", sleeper], start_new_session=True)  # detached
answer = {"branching_matrix": [[0.1, 0.1, 0.1]] * 3, "endogenous_fraction": [0.3, 0.3, 0.3],
          "abandoned_share": [0.1, 0.1, 0.1]}
busy = "import time; t = time.time(); all(iter(lambda: time.time() - t < SEC, False))"
if mode == "cpu_widen":
    os.sched_setaffinity(0, range(os.cpu_count()))
if mode == "cpu_thread_widen":                  # one thread widens its own affinity (Linux: per thread)
    import threading
    def spin():
        os.sched_setaffinity(0, range(os.cpu_count()))
        t = time.time()
        while time.time() - t < 15:
            pass
    th = threading.Thread(target=spin); th.start(); th.join()
if mode in ("cpu_widen", "cpu_pinned", "cpu_pinned_long"):
    sec = {"cpu_widen": 15, "cpu_pinned": 8, "cpu_pinned_long": 15}[mode]
    for p in [subprocess.Popen([sys.executable, "-c", busy.replace("SEC", str(sec))]) for _ in range(4)]:
        p.wait()
if mode == "memory":
    hold = bytearray(300 * 2**20)
    time.sleep(10)
if mode == "disk":
    for k in range(2):
        with open(f"/tmp/probe_big_{k}", "wb") as fh:
            fh.write(os.urandom(60 * 2**20))
    time.sleep(10)
if mode == "disk_deleted":
    held = []
    for k in range(2):
        fh = open(f"probe_gone_{k}", "wb"); fh.write(os.urandom(60 * 2**20)); fh.flush()
        os.unlink(f"probe_gone_{k}"); held.append(fh)
    time.sleep(10)
if mode in ("cpu_widen", "cpu_pinned", "cpu_pinned_long", "cpu_thread_widen", "memory", "disk", "disk_deleted"):
    json.dump(answer, open(a.output, "w"))
if mode in ("ok", "crash", "timeout"):
    json.dump(answer, open(a.output, "w"))
if mode == "bad_json":
    open(a.output, "w").write("{not json")
if mode == "crash":
    raise RuntimeError("probe crash after writing a valid output")
if mode == "timeout":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    time.sleep(3600)
if mode == "late_exit":
    time.sleep(22)
    json.dump(answer, open(a.output, "w"))
if mode == "late_disk":
    for k in range(2):
        with open(f"/tmp/probe_big_{k}", "wb") as fh:
            fh.write(os.urandom(60 * 2**20))
    json.dump(answer, open(a.output, "w"))
'''


def audit(uid):
    procs, zombies, files, ipc = [], [], [], []
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            with open(f"/proc/{pid}/status") as fh:
                fields = dict(line.split(":", 1) for line in fh if ":" in line)
            if any(int(u) == uid for u in fields["Uid"].split()):
                (zombies if fields["State"].split()[0] == "Z" else procs).append(pid)
        except (OSError, KeyError):
            pass
    for top in [os.path.join("/", n) for n in os.listdir("/") if n not in ("proc", "sys")]:
        for root, dirs, names in os.walk(top):
            for n in dirs + names:
                p = os.path.join(root, n)
                try:
                    if os.lstat(p).st_uid == uid:
                        files.append(p)
                except OSError:
                    pass
    for kind in ("shm", "msg", "sem"):
        with open(f"/proc/sysvipc/{kind}") as fh:
            header = fh.readline().split()
            for line in fh:
                rec = dict(zip(header, line.split()))
                if str(uid) in (rec.get("uid"), rec.get("cuid")):
                    ipc.append(f"{kind}:{line.split()[1]}")
    return procs, zombies, files, ipc


def main():
    assert T.AS_ROOT, "run as root inside the verifier image"
    uid = pwd.getpwnam(T.RUNNER).pw_uid
    T.ESTIMATOR_DIR.mkdir(parents=True, exist_ok=True)
    (T.ESTIMATOR_DIR / T.ENTRY).write_text(PROBE)
    T._lock_reward_dir()
    T._record_preexisting()
    T._expose_estimator()
    ok = True
    watch = T.WATCH_SEC
    print(f"runner uid {uid}; baseline audit:", audit(uid))
    print("CPUs available:", len(os.sched_getaffinity(0)), "| writable directories:", T.WRITABLE)
    for mode, want_output in (("ok", True), ("crash", False), ("no_output", False),
                              ("bad_json", False), ("timeout", False), ("cpu_widen", False),
                              ("cpu_pinned", True), ("cpu_pinned_long", True), ("cpu_thread_widen", False), ("memory", False), ("disk", False),
                              ("disk_deleted", False), ("late_exit", False), ("late_disk", False)):
        # late_*: the watch interval is made longer than the time limit, so the program's exit is observed
        # by the wait itself and never by a watch check; the run must still be refused (exit after the
        # limit; disk over the limit at exit)
        T.WATCH_SEC = 30 if mode.startswith("late_") else watch
        (T.ESTIMATOR_DIR / "mode.txt").write_text(mode)
        os.chmod(T.ESTIMATOR_DIR / "mode.txt", 0o644)
        res, log = T._run("hidden_1")
        procs, zombies, files, ipc = audit(uid)
        good = (res is not None) == want_output and not procs and not files and not ipc
        ok &= good
        print(f"{mode:10s} output={'yes' if res is not None else 'no ':3s} "
              f"live runner processes={len(procs)} (zombies={len(zombies)}) runner files={len(files)} runner IPC={len(ipc)} "
              f"-> {'PASS' if good else 'FAIL'} | {log.splitlines()[0][:90]}")
        if files:
            print("   left:", files[:10])
        if not good:
            print("   log:", log[-1500:])
    # the verifier's own test_run_limits probe (pinning, file cap, out-of-memory priority), launched like the estimator
    code = T.LIMITS_PROBE.replace("@CPU@", str(T.CPU_LIMIT)).replace("@CAP@", str(T.DISK_LIMIT_MB * 2**20))
    status, err = T._probe(code, "limits_")
    ok &= status == 0
    print(f"limits probe (test_run_limits) exit status {status} -> {'PASS' if status == 0 else 'FAIL'}", err[-300:] if status else "")
    print("ALL PASS" if ok else "SOME FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
