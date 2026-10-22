"""Exit-path isolation check for tests/test_state.py (run as root inside the verifier image).

usage (from WSL):  docker run --rm --network none -v <this dir>:/check:ro bout-verifier:local \
                       python3 /check/isolation_check.py

Calls the verifier's own _run() on hidden_1 once per exit path, with the time limit shortened to
20 s, using a probe program that before exiting leaves state everywhere it can: files directly
under /tmp, /var/tmp and /dev/shm and next to its working directory, a System V shared-memory
segment, a child in its own process group that ignores SIGTERM, and a detached (setsid) process.
Zombies (killed processes not yet reaped by the container's PID 1) are dead and only counted.
After every call it audits the whole container: no process of the runner account, no file owned
by it anywhere, no IPC object owned by it, and only the 'ok' path may yield output. Prints one
line per path and exits non-zero if any audit fails.
"""
import json
import os
import pwd
import sys

sys.path.insert(0, "/tests")
import test_state as T  # noqa: E402

T.CALL_TIMEOUT_SEC = 20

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
answer = {"mean_encamped": 20.0, "tw_mean_encamped": 30.0, "mean_travelling": 6.0, "tw_mean_travelling": 9.0}
if mode in ("ok", "crash", "timeout"):
    json.dump(answer, open(a.output, "w"))
if mode == "bad_json":
    open(a.output, "w").write("{not json")
if mode == "crash":
    raise RuntimeError("probe crash after writing a valid output")
if mode == "timeout":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    time.sleep(3600)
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
    print(f"runner uid {uid}; baseline audit:", audit(uid))
    for mode, want_output in (("ok", True), ("crash", False), ("no_output", False),
                              ("bad_json", False), ("timeout", False)):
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
    print("ALL PASS" if ok else "SOME FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
