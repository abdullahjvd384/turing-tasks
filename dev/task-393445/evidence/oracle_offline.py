"""Offline oracle run of task 393445 in the agent image (slc-agent:local), as Harbor's oracle agent would run it but
with no network: --network none, 2 CPUs, 4096 MB (task.toml [environment]). tasks/task-393445/solution is copied into
the container as /solution (tar stream, no bind mount), `bash /solution/solve.sh` runs, and /root/estimator is copied
out as the oracle artifact that verifier_runs.py grades five times.

usage: python oracle_offline.py <task_dir> <artifact_dir> <log_file>
Logs solve.sh's output, the exit status, the seconds, the artifact's file list and sha256 of the artifact's
estimate.py against solution/estimate.py. Exit 1 if solve.sh fails or the two files differ.
"""
import hashlib
import shutil
import sys
import tarfile
import io
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_controls as RC  # noqa: E402


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    task, artifact, log = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve()
    if artifact.exists():
        shutil.rmtree(artifact)
    artifact.mkdir(parents=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"agent image {RC.AIMG} {RC.image_id(RC.AIMG)}",
             "docker create " + " ".join(RC.RES) + f" {RC.AIMG} bash /solution/solve.sh  (solution/ copied in as /solution)"]
    # tar of the solution folder under the name solution/, extracted at / -> /solution
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as tar:
        sol = task / "solution"
        tar.add(sol, arcname="solution", recursive=False)
        for f in sorted(sol.rglob("*")):
            if "__pycache__" in f.parts or f.suffix == ".pyc":
                continue
            tar.add(f, arcname="solution/" + f.relative_to(sol).as_posix(), recursive=False)
    cid = RC.create("slcoracle", RC.AIMG, "bash", "/solution/solve.sh")
    try:
        RC.put(cid, "/", buf.getvalue())
        RC.start_in_slot(cid)
        t0 = time.time()
        status, timed_out = RC.wait(cid, timeout=18000)
        seconds = round(time.time() - t0, 1)
        out, err = RC.logs(cid)
        cp = RC.sh("docker", "cp", f"{cid}:/root/estimator/.", str(artifact))
    finally:
        RC.remove(cid)
    lines += ["--- solve.sh stdout ---", out.rstrip(), "--- solve.sh stderr ---", err.rstrip()[-4000:], "---"]
    files = sorted(p.relative_to(artifact).as_posix() for p in artifact.rglob("*"))
    lines.append(f"offline oracle: exit {status}, {seconds} s, host timeout {timed_out}, "
                 f"docker cp out: {'ok' if cp.returncode == 0 else cp.stderr.strip()}")
    lines.append(f"artifact files: {' '.join(files) or '(none)'}")
    ref = task / "solution" / "estimate.py"
    art = artifact / "estimate.py"
    h_ref = hashlib.sha256(ref.read_bytes()).hexdigest()
    h_art = hashlib.sha256(art.read_bytes()).hexdigest() if art.exists() else "missing"
    lines.append(f"{h_art}  oracle_artifact/estimate.py")
    lines.append(f"{h_ref}  solution/estimate.py")
    same = h_art == h_ref
    lines.append(f"artifact estimate.py identical to solution/estimate.py: {same}")
    extra = [f for f in files if f != "estimate.py"]
    if extra:
        lines.append(f"WARNING: the artifact holds more than estimate.py: {extra}")
    text = "\n".join(lines) + "\n"
    log.write_text(text, encoding="utf-8", newline="\n")
    print(text, flush=True)
    sys.exit(0 if status == 0 and same else 1)


if __name__ == "__main__":
    main()
