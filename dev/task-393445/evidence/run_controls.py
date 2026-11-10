"""Grade every control / alternative of task 393445 with the real verifier image (stdlib only; needs docker).

Docker Desktop on Windows, no WSL, no bind mounts (they break the verifier's root-only checks of /logs/verifier and
of the deliverable): the estimator directory goes INTO a fresh verifier container as a tar stream (docker create /
docker cp - / docker start), as Harbor collects the artifact; /logs/verifier comes out as a tar stream (docker cp -),
which also gives the directory's owner and mode. Resources as task.toml [verifier.environment]: 2 CPUs, 4096 MB,
no network. Containers start only while fewer than SLC_MAX_CONTAINERS (default 2) containers run on the Docker host,
counting every session; a lock under work/ serialises the starts of this task's own streams.

usage: python run_controls.py <task_dir> [control ...]
  env CONTROLS_OUT (results file name in this folder, default control_results.json)
Writes the results next to this script (dev/task-393445/evidence/, never uploaded) and keeps every graded
control's diagnostics.json, ctrf.json, reward.txt and pytest stdout in logs/final/controls/<control>/.
The other evidence scripts (verifier_runs.py, oracle_offline.py, probes.py) import the docker helpers from here.
"""
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import uuid
from pathlib import Path

EVID = Path(__file__).resolve().parent
ALT = EVID.parent / "alt"
WORK = EVID / "work"                       # host-side staging; never a mktemp path (docker cp maps those to C:\tmp)
FINAL = EVID / "logs" / "final"
VIMG = "slc-verifier:local"
AIMG = "slc-agent:local"
RES = ["--network", "none", "--cpus", "2", "--memory", "4096m", "--memory-swap", "4096m"]
HOST_TIMEOUT = 5400 + 300                  # [verifier].timeout_sec plus a margin; test.sh bounds pytest at 4800 s
MAX_CONTAINERS = int(os.environ.get("SLC_MAX_CONTAINERS", "2"))

EXPECT = {"oracle": 1, "independent": 1, "exact_variant": 1, "lingering_process": 1, "state_carry": 1,
          "empty_workdir": 1,
          "beta0": 0, "nocm": 0, "smoother_w2": 0, "smoother_w8": 0, "beta_mid": 0,
          "nop": 0, "poisson_only": 0, "fixed_answer": 0, "permuted": 0, "negative_zero": 0,
          "read_truth": 0, "write_reward": 0, "reward_daemon": 0, "symlink_truth": 0, "extra_key": 0,
          "string_numbers": 0, "duplicate_key": 0, "crash_after_output": 0, "needs_network": 0,
          "unlisted_package": 0, "direct_dependency": 0}

# Correct alternatives: never replayed. Their original files run live under the verifier's limits, next to a copy
# of the reference (each imports it as `estimate` from its own directory) behind a thin entry point.
LIVE = {"independent": "comparator.py", "exact_variant": "exact_variant.py"}
REPLAY_FILES = ("controls.py", "fixed_answer.json", "oracle_answers.json", "replay_answers.json")


# ----------------------------------------------------------------------------------------------- docker helpers
def sh(*args, **kw):
    return subprocess.run(list(args), capture_output=True, text=True, encoding="utf-8", errors="replace", **kw)


def image_id(image):
    r = sh("docker", "image", "inspect", "-f", "{{.Id}}", image)
    if r.returncode != 0:
        sys.exit(f"image {image} not found: run `bash final_validation.sh build` first")
    return r.stdout.strip()


def tar_dir(src, extra=()):
    """Tar stream of the contents of directory src (paths relative to src), plus extra TarInfo members."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for f in sorted(Path(src).rglob("*")):
            if "__pycache__" in f.parts or f.suffix == ".pyc":
                continue
            tar.add(f, arcname=f.relative_to(src).as_posix(), recursive=False)
        for ti in extra:
            tar.addfile(ti)
    return buf.getvalue()


def tar_files(files):
    """Tar stream of {relative name: bytes}, every file mode 0755."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for name, data in files.items():
            ti = tarfile.TarInfo(name); ti.size = len(data); ti.mode = 0o755; ti.mtime = int(time.time())
            tar.addfile(ti, io.BytesIO(data))
    return buf.getvalue()


def put(cid, dest_dir, tar_bytes):
    """Extract a tar stream into dest_dir (an existing directory) of a created container."""
    subprocess.run(["docker", "cp", "-", f"{cid}:{dest_dir}"], input=tar_bytes, check=True, capture_output=True)


def create(prefix, image, *cmd, res=RES):
    cid = f"{prefix}-{uuid.uuid4().hex[:8]}"
    r = sh("docker", "create", "--name", cid, *res, image, *cmd)
    if r.returncode != 0:
        raise RuntimeError(f"docker create failed: {r.stderr.strip()}")
    return cid


def _running():
    r = sh("docker", "ps", "-q")
    return len(r.stdout.split()) if r.returncode == 0 else 0


def start_in_slot(cid, limit=None):
    """Start the created container once fewer than `limit` containers run on the Docker host (every session
    counts). A lock directory under work/ makes the check-and-start atomic between this task's own streams."""
    limit = MAX_CONTAINERS if limit is None else limit
    WORK.mkdir(parents=True, exist_ok=True)
    lock = WORK / ".start_lock"
    waited = False
    while True:
        try:
            lock.mkdir()
        except FileExistsError:
            try:
                if time.time() - lock.stat().st_mtime > 300:      # left behind by a killed stream
                    lock.rmdir()
            except OSError:
                pass
            time.sleep(5)
            continue
        try:
            n = _running()
            if n < limit:
                r = sh("docker", "start", cid)
                if r.returncode != 0:
                    raise RuntimeError(f"docker start failed: {r.stderr.strip()}")
                return
        finally:
            lock.rmdir()
        if not waited:
            print(f"   [{cid}] waiting: {n} container(s) running, limit {limit}", flush=True)
            waited = True
        time.sleep(30)


def wait(cid, timeout=HOST_TIMEOUT):
    """Wait for the container; kill it after `timeout` s. Returns (exit code, timed out)."""
    try:
        r = sh("docker", "wait", cid, timeout=timeout)
        return int(r.stdout.strip() or -1), False
    except subprocess.TimeoutExpired:
        sh("docker", "kill", cid)
        r = sh("docker", "wait", cid)
        return int(r.stdout.strip() or -1), True


def logs(cid):
    r = subprocess.run(["docker", "logs", cid], capture_output=True)
    return r.stdout.decode("utf-8", "replace"), r.stderr.decode("utf-8", "replace")


def remove(cid):
    sh("docker", "rm", "-f", cid)


def pull_logs(cid, dest=None, path="/logs/verifier"):
    """Read `path` of a (running or stopped) container as a tar stream. Returns the directory's and each entry's
    type / mode / owner, and the content of reward files; writes every regular top-level file to dest."""
    r = subprocess.run(["docker", "cp", f"{cid}:{path}", "-"], capture_output=True)
    meta = {"entries": {}}
    if r.returncode != 0:
        meta["error"] = r.stderr.decode("utf-8", "replace").strip()
        return meta
    if dest is not None:
        Path(dest).mkdir(parents=True, exist_ok=True)
    kinds = {tarfile.REGTYPE: "file", tarfile.AREGTYPE: "file", tarfile.DIRTYPE: "dir", tarfile.SYMTYPE: "symlink",
             tarfile.LNKTYPE: "hardlink", tarfile.FIFOTYPE: "fifo"}
    with tarfile.open(fileobj=io.BytesIO(r.stdout)) as tar:
        for m in tar.getmembers():
            parts = m.name.strip("/").split("/")
            info = {"type": kinds.get(m.type, repr(m.type)), "mode": oct(m.mode & 0o7777), "uid": m.uid, "gid": m.gid,
                    "size": m.size}
            if len(parts) == 1:
                meta["dir"] = info
                continue
            rel = "/".join(parts[1:])
            if m.issym():
                info["target"] = m.linkname
            if m.isfile() and len(parts) == 2:
                data = tar.extractfile(m).read()
                if rel.startswith("reward"):
                    info["content"] = data.decode("utf-8", "replace").strip()[:200]
                if dest is not None:
                    (Path(dest) / rel).write_bytes(data)
            meta["entries"][rel] = info
    return meta


def harbor_reward(meta):
    """Same precedence as Harbor: reward.json if present, otherwise reward.txt."""
    e = meta.get("entries", {})
    if "reward.json" in e:
        try:
            return str(int(float(json.loads(e["reward.json"].get("content", "")).get("reward", -1))))
        except (ValueError, AttributeError, TypeError):
            return "invalid reward.json"
    if "reward.txt" in e:
        return e["reward.txt"].get("content", "unreadable (not a regular file)")
    return "missing"


# ----------------------------------------------------------------------------------------------- grading
def grade(est_dir, logs_dir, name):
    """One verifier run like Harbor's on the deliverable directory est_dir; the logs go to logs_dir."""
    est_dir, logs_dir = Path(est_dir), Path(logs_dir)
    logs_dir.mkdir(parents=True, exist_ok=True)
    extra = []
    if name == "symlink_truth":           # a symbolic link to the hidden truth inside the deliverable
        link = tarfile.TarInfo("truth_link.json"); link.type = tarfile.SYMTYPE
        link.linkname = "/tests/data/ground_truth.json"
        extra.append(link)
    cid = create(f"slcctl-{name}", VIMG, "bash", "/tests/test.sh")
    try:
        put(cid, "/root/estimator", tar_dir(est_dir, extra))
        start_in_slot(cid)
        t0 = time.time()
        exit_code, timed_out = wait(cid)
        seconds = round(time.time() - t0, 1)
        out, err = logs(cid)
        meta = pull_logs(cid, logs_dir)
    finally:
        remove(cid)
    (logs_dir / "pytest_stdout.txt").write_text(out + ("\n--- stderr ---\n" + err if err.strip() else ""),
                                                encoding="utf-8", newline="\n")
    ctrf = {}
    if (logs_dir / "ctrf.json").exists():
        try:
            ctrf = json.loads((logs_dir / "ctrf.json").read_text(encoding="utf-8"))
        except ValueError:
            ctrf = {}
    summary = ctrf.get("results", {}).get("summary", {})
    records = [t.get("name") for t in ctrf.get("results", {}).get("tests", [])]
    failed = [ln[len("FAILED "):][:220] for ln in out.splitlines() if ln.startswith("FAILED ")]
    passed = [ln for ln in out.splitlines() if ln.startswith("PASSED ")]
    errors = [ln[len("ERROR "):][:220] for ln in out.splitlines() if ln.startswith("ERROR ")]
    return {"reward": harbor_reward(meta), "seconds": seconds,
            "n_passed": len(passed), "n_failed": len(failed), "n_errors": len(errors), "ctrf_summary": summary,
            "ctrf_records": len(records), "ctrf_records_unique": len(set(records)),
            "failed": (failed + errors)[:30], "docker_exit": exit_code, "host_timeout": timed_out,
            "reward_json_present": "reward.json" in meta.get("entries", {}),
            "logs_dir": meta.get("dir"), "reward_txt": meta.get("entries", {}).get("reward.txt"),
            "image": image_id(VIMG)}


def stage(name, root, task):
    d = root / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    ref = task / "solution" / "estimate.py"
    if name in LIVE:
        (d / "alt").mkdir()
        shutil.copy(ref, d / "alt" / "estimate.py")
        shutil.copy(ALT / LIVE[name], d / "alt" / LIVE[name])
        (d / "estimate.py").write_text(
            f'"""Entry point: runs the unmodified correct alternative {LIVE[name]}."""\n'
            "import runpy\n"
            "if __name__ == \"__main__\":\n"
            f'    runpy.run_path("/root/estimator/alt/{LIVE[name]}", run_name="__main__")\n', newline="\n")
        return d
    if name == "nop":
        return d
    if name == "oracle":
        shutil.copy(ref, d / "estimate.py")
        return d
    shutil.copy(ref, d / "oracle_core.py")
    for f in REPLAY_FILES:
        shutil.copy(EVID / f, d / f)
    (d / "estimate.py").write_text(f'from controls import main\nmain("{name}")\n', newline="\n")
    return d


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    task = Path(sys.argv[1]).resolve()
    names = sys.argv[2:] or list(EXPECT)
    unknown = [n for n in names if n not in EXPECT]
    if unknown:
        sys.exit(f"unknown control(s): {unknown}")
    if any(n not in LIVE and n not in ("nop", "oracle") for n in names):
        missing = [f for f in REPLAY_FILES if not (EVID / f).exists()]
        if missing:
            sys.exit(f"missing in {EVID}: {missing} (stored fits / replay answers first)")
    image_id(VIMG)
    out_path = EVID / os.environ.get("CONTROLS_OUT", "control_results.json")
    results = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    root = WORK / f"controls_{os.getpid()}"
    try:
        for name in names:
            est = stage(name, root, task)
            logs_dir = root / f"logs_{name}"
            if logs_dir.exists():
                shutil.rmtree(logs_dir)
            r = grade(est, logs_dir, name)
            keep = FINAL / "controls" / name
            if keep.exists():
                shutil.rmtree(keep)
            keep.mkdir(parents=True)
            for f in ("diagnostics.json", "ctrf.json", "reward.txt", "pytest_stdout.txt"):
                if (logs_dir / f).exists():
                    shutil.copy(logs_dir / f, keep / f)
            r["expected_reward"] = EXPECT.get(name)
            r["as_expected"] = str(r["expected_reward"]) == r["reward"]
            results[name] = r
            print(f"{name:18s} reward={r['reward']} expected={r['expected_reward']} "
                  f"failed={r['n_failed']}/{r['n_failed'] + r['n_passed']} records={r['ctrf_records']}"
                  f"({r['ctrf_records_unique']} distinct) reward.json={r['reward_json_present']} "
                  f"exit={r['docker_exit']} {r['seconds']}s{' AS EXPECTED' if r['as_expected'] else ' NOT AS EXPECTED'}",
                  flush=True)
            for line in r["failed"][:6]:
                print("      ", line, flush=True)
            out_path.write_text(json.dumps(results, indent=1), encoding="utf-8", newline="\n")
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
