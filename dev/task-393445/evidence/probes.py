"""Reward fault probes, the read-only probe, the in-image regeneration check and the exit-path isolation check of task
393445, with the real verifier image (slc-verifier:local). Files go in and logs come out with docker cp tar streams
(no bind mounts), as in run_controls.py; every container of one call runs after the previous one is removed.

  faults     collect  the test module fails at import (pytest exit 2)                -> reward.txt 0, no reward.json
             bound    test.sh with the 4800-s session bound replaced by 20 s          -> reward.txt 0, no reward.json
             sigterm  docker stop (SIGTERM) 20 s into the first estimator run         -> reward.txt 0, no reward.json
             sigkill  docker kill -s KILL 20 s into the first estimator run           -> reward.txt 0, no reward.json
             readonly probe_readonly.py: the deliverable is read-only for the runner after _expose_estimator
             (owner, mode and content of /logs/verifier are read from the container's tar stream)
  regen      tests/generate_data.py inside the image reproduces /tests/data and the development data byte for byte;
             the image's /tests files are the current tests/ files (sha256)
  isolation  python3 /tests/isolation_check.py, no container CPU limit, started only on an idle Docker host

usage: python probes.py <task_dir> <out_dir> [faults] [regen] [isolation]      (default: faults regen)
Writes <out_dir>/fault_probes.log, regeneration.log, isolation_check.log. Exit 1 if a probe fails.
"""
import hashlib
import io
import json
import sys
import tarfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_controls as RC  # noqa: E402

EVID = Path(__file__).resolve().parent
BOUND_OLD = "timeout --kill-after=20 4800 pytest"
BOUND_NEW = "timeout --kill-after=5 20 pytest"
FIND_RUN = r"""
import os
for p in filter(str.isdigit, os.listdir('/proc')):
    try:
        c = open('/proc/%s/cmdline' % p, 'rb').read().split(b'\0')
    except OSError:
        continue
    if b'/root/estimator/estimate.py' in c and b'--data-dir' in c:
        print('RUNNING'); break
"""


class Log:
    def __init__(self, path):
        self.path, self.lines = Path(path), []

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        self.lines.append(s)

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("\n".join(self.lines) + "\n", encoding="utf-8", newline="\n")


def describe(meta):
    d = meta.get("dir", {})
    parts = [f"/logs/verifier {d.get('type')} mode {d.get('mode')} owner {d.get('uid')}:{d.get('gid')}"]
    for name, e in sorted(meta.get("entries", {}).items()):
        s = f"{name} ({e['type']} mode {e['mode']} owner {e['uid']}:{e['gid']}"
        s += f", content {e['content']!r})" if "content" in e else f", {e['size']} bytes)"
        parts.append(s)
    if "error" in meta:
        parts.append("docker cp error: " + meta["error"])
    return "; ".join(parts)


def verifier_probe(say, task, name, replace=None, stop=None):
    """The reference as deliverable; `replace` = {dir in the container: {file: bytes}} overrides verifier files;
    `stop` = TERM / KILL: signal the container 20 s after the first estimator run started."""
    cid = RC.create(f"slcprobe-{name}", RC.VIMG, "bash", "/tests/test.sh")
    note = ""
    try:
        RC.put(cid, "/root/estimator", RC.tar_files({"estimate.py": (task / "solution" / "estimate.py").read_bytes()}))
        for dest, files in (replace or {}).items():
            RC.put(cid, dest, RC.tar_files(files))
        RC.start_in_slot(cid)
        t0 = time.time()
        if stop is None:
            code, timed_out = RC.wait(cid)
        else:
            seen = None
            while time.time() - t0 < 1800:
                r = RC.sh("docker", "exec", cid, "python3", "-c", FIND_RUN)
                if "RUNNING" in r.stdout:
                    seen = time.time() - t0
                    break
                if RC.sh("docker", "inspect", "-f", "{{.State.Running}}", cid).stdout.strip() != "true":
                    break
                time.sleep(5)
            if seen is None:
                note = "first estimator run NOT detected; "
            else:
                time.sleep(20)
                note = f"first estimator run detected {seen:.0f} s after start; signal at {time.time() - t0:.0f} s; "
            if stop == "TERM":
                RC.sh("docker", "stop", "-t", "30", cid)
            else:
                RC.sh("docker", "kill", "-s", "KILL", cid)
            code, timed_out = RC.wait(cid, timeout=120)
        out, err = RC.logs(cid)
        meta = RC.pull_logs(cid)
    finally:
        RC.remove(cid)
    e = meta.get("entries", {})
    ok = (e.get("reward.txt", {}).get("type") == "file" and e["reward.txt"].get("content") == "0"
          and "reward.json" not in e and "NOT detected" not in note)
    say(f"{name}: {note}container exit {code}, {time.time() - t0:.0f} s; Harbor reward {RC.harbor_reward(meta)}; "
        f"{'PASS' if ok else 'FAIL'} (reward.txt 0, no reward.json)")
    say("    " + describe(meta))
    for ln in (out.strip().splitlines()[-2:] + err.strip().splitlines()[-2:]):
        say("    |", ln[:160])
    return ok


def faults(task, out):
    say = Log(out / "fault_probes.log")
    say(f"== reward fault probes (verifier image {RC.VIMG} {RC.image_id(RC.VIMG)}, the reference as deliverable)")
    test_sh = (task / "tests" / "test.sh").read_text(encoding="utf-8")
    bounded = test_sh.replace(BOUND_OLD, BOUND_NEW)
    n = bounded.count(BOUND_NEW)
    say(f"session-bound substitution lines ({BOUND_OLD!r} -> {BOUND_NEW!r}): {n}")
    ok = n == 1
    ok &= verifier_probe(say, task, "collect",
                         {"/tests": {"test_state.py": b'raise RuntimeError("probe: the test module fails at import")\n'}})
    ok &= verifier_probe(say, task, "bound", {"/tests": {"test.sh": bounded.encode("utf-8")}})
    ok &= verifier_probe(say, task, "sigterm", stop="TERM")
    ok &= verifier_probe(say, task, "sigkill", stop="KILL")
    say("== deliverable with the runner's uid: read-only after _expose_estimator (probe_readonly.py, root, verifier image)")
    cid = RC.create("slcprobe-ro", RC.VIMG, "python3", "/probe_readonly.py")
    try:
        RC.put(cid, "/", RC.tar_files({"probe_readonly.py": (EVID / "probe_readonly.py").read_bytes()}))
        RC.start_in_slot(cid)
        code, _ = RC.wait(cid, timeout=600)
        o, e = RC.logs(cid)
    finally:
        RC.remove(cid)
    for ln in (o + e).strip().splitlines():
        say("   ", ln)
    ok &= "read-only probe: PASS" in o
    say(f"fault probes and read-only probe: {'ALL PASS' if ok else 'FAILURES'}")
    say.save()
    return ok


def regen(task, out):
    say = Log(out / "regeneration.log")
    say(f"== regeneration inside the verifier image {RC.VIMG} {RC.image_id(RC.VIMG)}")
    names = ("test_state.py", "test.sh", "generate_data.py", "isolation_check.py", "Dockerfile")
    host = {n: hashlib.sha256((task / "tests" / n).read_bytes()).hexdigest() for n in names}
    script = ("cd /tmp; python3 /tests/generate_data.py /tmp/regen > /tmp/regen.out || { cat /tmp/regen.out; exit 3; }; "
              "cat /tmp/regen.out; "
              "echo hidden files: $(find /tmp/regen/tests/data -name 'hidden_*.csv' | wc -l), "
              "development files: $(find /tmp/regen/environment/data -name '*.csv' | wc -l); "
              "diff -r /tmp/regen/tests/data /tests/data && echo 'REGEN hidden files and ground_truth.json: identical'; "
              "diff -r /tmp/regen/environment/data /devdata && echo 'REGEN development files: identical'; "
              "sha256sum /tests/data/ground_truth.json; "
              "for f in " + " ".join(names) + "; do echo IMAGEHASH $f $(sha256sum /tests/$f | cut -d' ' -f1); done; "
              "python3 -c 'import numpy, scipy; print(\"numpy\", numpy.__version__, \"scipy\", scipy.__version__)'")
    cid = RC.create("slcprobe-regen", RC.VIMG, "bash", "-c", script)
    try:
        dev = task / "environment" / "data"
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as tar:
            tar.add(dev, arcname="devdata", recursive=False)
            for f in sorted(dev.rglob("*")):
                tar.add(f, arcname="devdata/" + f.relative_to(dev).as_posix(), recursive=False)
        RC.put(cid, "/", buf.getvalue())
        RC.start_in_slot(cid)
        code, _ = RC.wait(cid, timeout=3600)
        o, e = RC.logs(cid)
    finally:
        RC.remove(cid)
    stale = []
    for ln in (o + e).strip().splitlines():
        if ln.startswith("IMAGEHASH "):
            _, n, h = ln.split()[:3]
            same = host.get(n) == h
            stale += [] if same else [n]
            say(f"    /tests/{n}: {'same as' if same else 'DIFFERS FROM'} tasks/task-393445/tests/{n}")
        else:
            say("   ", ln)
    ok = (code != 3 and "REGEN hidden files and ground_truth.json: identical" in o
          and "REGEN development files: identical" in o and not stale)
    say(f"regeneration: {'PASS' if ok else 'FAIL'}" + (f" (image stale for {stale}: rebuild)" if stale else ""))
    say.save()
    return ok


def isolation(task, out):
    say = Log(out / "isolation_check.log")
    say(f"== exit-path isolation check (python3 /tests/isolation_check.py, {RC.VIMG} {RC.image_id(RC.VIMG)}, "
        "--network none, no container CPU or memory limit; started only when no other container runs)")
    cid = RC.create("slcprobe-iso", RC.VIMG, "python3", "/tests/isolation_check.py", res=["--network", "none"])
    try:
        RC.start_in_slot(cid, limit=int(__import__("os").environ.get("SLC_ISO_LIMIT", "1")))   # 1 = idle Docker host
        t0 = time.time()
        code, timed_out = RC.wait(cid, timeout=3600)
        o, e = RC.logs(cid)
    finally:
        RC.remove(cid)
    for ln in (o + e).rstrip().splitlines():
        say(ln)
    say(f"isolation exit {code}, {time.time() - t0:.0f} s, host timeout {timed_out}: {'PASS' if code == 0 else 'FAIL'}")
    say.save()
    return code == 0


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    task, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    what = sys.argv[3:] or ["faults", "regen"]
    funcs = {"faults": faults, "regen": regen, "isolation": isolation}
    bad = [w for w in what if w not in funcs]
    if bad:
        sys.exit(f"unknown probe group(s): {bad}")
    ok = True
    for w in what:
        ok &= funcs[w](task, out)
    print(json.dumps({w: "done" for w in what}), "ALL PASS" if ok else "FAILURES", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
