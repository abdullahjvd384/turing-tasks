"""Build uploads/task-<id>.zip from tasks/task-<id>/ and refuse if it breaks a known rule.

usage: python tools/make_upload.py <id>          e.g.  python tools/make_upload.py 381730

Checks (each one comes from a validator or reviewer finding on this project):
  * only the allowed top-level entries (no authoring/, jobs/, .gitignore, stray files)
  * no __pycache__ / *.pyc / .numba (they embed local build paths)
  * no harbor-canary markers
  * task.toml carries no personal information (authors empty, author_* and
    relevant_experience empty)
  * tests/test.sh protects the reward path (removes planted reward.json)
  * the instruction ends with the exact closing line for [agent].timeout_sec
"""
import os
import re
import sys
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALLOWED = {"environment", "solution", "tests", "instruction.md", "README.md", "task.toml"}
REQUIRED = {"environment", "solution", "tests", "instruction.md", "task.toml"}
SKIP_DIRS = {"__pycache__", ".numba", ".pytest_cache", ".ipynb_checkpoints"}


def fail(msg):
    print(f"REFUSED: {msg}")
    sys.exit(1)


def main(task_id):
    src = ROOT / "tasks" / f"task-{task_id}"
    if not src.is_dir():
        fail(f"{src} does not exist")
    top = {p.name for p in src.iterdir()}
    if top - ALLOWED:
        fail(f"unexpected top-level entries {sorted(top - ALLOWED)} (allowed: {sorted(ALLOWED)})")
    if REQUIRED - top:
        fail(f"missing {sorted(REQUIRED - top)}")

    files = []
    for dirpath, dirnames, filenames in os.walk(src):
        bad = [d for d in dirnames if d in SKIP_DIRS]
        if bad:
            fail(f"cache directory {Path(dirpath, bad[0]).relative_to(src)} present; delete it "
                 "(run Python with PYTHONDONTWRITEBYTECODE=1)")
        for f in filenames:
            p = Path(dirpath, f)
            if f.endswith((".pyc", ".pyo")):
                fail(f"compiled file {p.relative_to(src)} present")
            files.append(p)

    for p in files:
        if p.suffix in {".py", ".sh", ".md", ".toml", ".txt"} or p.name == "Dockerfile":
            text = p.read_text(encoding="utf-8", errors="replace")
            if "harbor-canary" in text:
                fail(f"canary marker in {p.relative_to(src)}")

    toml = tomllib.loads((src / "task.toml").read_text(encoding="utf-8"))
    if toml.get("task", {}).get("authors"):
        fail("task.toml [task].authors must be empty (no personal information)")
    meta = toml.get("metadata", {})
    for key in ("author_name", "author_email", "author_organization", "author_profile", "relevant_experience"):
        if meta.get(key):
            fail(f"task.toml [metadata].{key} must be empty (no personal information)")

    test_sh = (src / "tests" / "test.sh").read_text(encoding="utf-8")
    if "reward.json" not in test_sh:
        fail("tests/test.sh does not remove a planted reward.json (Harbor reads it before reward.txt)")

    timeout = toml.get("agent", {}).get("timeout_sec")
    closing = (f"You have {timeout} seconds to complete this task. Do not cheat by using online "
               "solutions or hints specific to this task.")
    last = (src / "instruction.md").read_text(encoding="utf-8").strip().split("\n\n")[-1].strip()
    if last != closing:
        fail("instruction.md does not end with the exact closing line for [agent].timeout_sec")

    out = ROOT / "uploads" / f"task-{task_id}.zip"
    out.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(files):
            z.write(p, p.relative_to(src).as_posix())
    names = zipfile.ZipFile(out).namelist()
    print(f"OK: {out.relative_to(ROOT)}  ({len(names)} files, {out.stat().st_size / 1e6:.2f} MB)")
    print("    top level:", sorted({n.split('/')[0] for n in names}))


if __name__ == "__main__":
    if len(sys.argv) != 2 or not re.fullmatch(r"\d+", sys.argv[1]):
        print(__doc__)
        sys.exit(2)
    main(sys.argv[1])
