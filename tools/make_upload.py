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
  * the instruction states the grading CPUs and memory of [verifier.environment] (blocking
    Execution contract check, #381775 auto review 2026-10-15)
  * a verifier that executes submitted code has no pipes to it, ignores the output of a run with a
    non-zero exit, and the instruction says so (Reference-Object Anti-Cheat isolation, same review)
  * the README has an Identifiability paragraph (Task Clarity check 4, post-eval review 2026-10-15)
  * script validation (qualityChecks, 2026-10-16): solution/ holds solve.sh plus code/data files only;
    every Dockerfile `pip install` is its own RUN line of exact name==x.y.z pins (no -r, no &&, no
    continuation); tests/Dockerfile installs pytest==8.4.1 pytest-json-ctrf==0.3.5; test.sh uses the
    literal paths --ctrf /logs/verifier/ctrf.json and echo 0/1 > /logs/verifier/reward.txt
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
# extensions Turing's script validation accepts in solution/ besides solve.sh
SOLUTION_EXT = set(".py .sh .r .jl .c .h .cpp .hpp .f .f90 .m .csv .tsv .json .jsonl .ndjson .npy .npz "
                   ".parquet .parq .h5 .hdf5 .fits .pkl .txt .dat .nc .mat .xyz .pdb .cif .fasta .fa "
                   ".fastq .vcf .sdf .mol2 .gz".split())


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

    instruction = (src / "instruction.md").read_text(encoding="utf-8")
    flat = re.sub(r"\s+", " ", instruction)
    venv = toml.get("verifier", {}).get("environment") or toml.get("environment", {})
    cpus, mem = venv.get("cpus"), venv.get("memory_mb")
    if cpus is None or mem is None:
        fail("task.toml [verifier.environment] must set cpus and memory_mb explicitly "
             "(Harbor does not inherit them from [environment])")
    cpu_pat = rf"\b{int(cpus)} CPUs?\b" if int(cpus) == cpus else rf"\b{cpus} CPUs?\b"
    mem_pats = [rf"\b{int(mem)} MB\b"] + ([rf"\b{mem // 1024} GB\b"] if mem % 1024 == 0 else [])
    if not re.search(cpu_pat, flat) or not any(re.search(m, flat) for m in mem_pats):
        fail(f"instruction.md must state the grading limits of [verifier.environment]: {cpus} CPUs and "
             f"{mem} MB of memory, as per-run limits next to the time limit (Execution contract)")

    test_py = src / "tests" / "test_state.py"
    if test_py.is_file() and "subprocess" in test_py.read_text(encoding="utf-8"):
        code = test_py.read_text(encoding="utf-8")
        if re.search(r"capture_output\s*=\s*True|subprocess\.PIPE", code):
            fail("tests/test_state.py talks to the submitted program through pipes; use DEVNULL for "
                 "stdin/stdout and a root-only stderr file (see tasks/task-381775/tests/test_state.py)")
        if not re.search(r"returncode\s*(!=|==)\s*0", code):
            fail("tests/test_state.py never requires exit status 0; a crashed run must yield no output")
        if not re.search(r"exits? with (a )?status 0|exit status (of )?0", flat):
            fail('instruction.md must state that a run counts only if the program exits with status 0')

    readme = src / "README.md"
    if readme.is_file() and "Identifiability" not in readme.read_text(encoding="utf-8"):
        fail("README.md has no Identifiability paragraph: state the restrictions that identify the scored "
             "quantity, the bound they imply and the evidence (Task Clarity check 4, #381775 post-eval review)")

    # Turing script validation (qualityChecks run #83484, 2026-10-16) matches these literally
    sol = src / "solution"
    if not (sol / "solve.sh").is_file():
        fail("solution/solve.sh missing")
    for p in files:
        if sol in p.parents and p.name != "solve.sh" and p.suffix.lower() not in SOLUTION_EXT:
            fail(f"{p.relative_to(src)}: solution/ may hold only solve.sh and code/data files "
                 f"({' '.join(sorted(SOLUTION_EXT))}); ship Markdown records as .txt")
    for df in (src / "environment" / "Dockerfile", src / "tests" / "Dockerfile"):
        if not df.is_file():
            continue
        text = df.read_text(encoding="utf-8")
        logical = re.sub(r"\\\n", " ", text).splitlines()
        for line in logical:
            if "pip install" not in line:
                continue
            cmd = line.split("pip install", 1)[1]
            if not line.lstrip().startswith("RUN ") or re.search(r"&&|;|\|", cmd):
                fail(f"{df.relative_to(src)}: put each pip install in its own RUN line with nothing after it: {line.strip()}")
            for tok in cmd.split():
                if tok.startswith("-"):
                    if tok in ("-r", "--requirement", "-e", "--editable"):
                        fail(f"{df.relative_to(src)}: list exact pins in the Dockerfile instead of {tok}")
                    continue
                if not re.fullmatch(r"[A-Za-z0-9_.\-\[\]]+==[0-9][A-Za-z0-9_.+\-]*", tok):
                    fail(f"{df.relative_to(src)}: '{tok}' is not pinned as name==x.y.z")
    tdf = src / "tests" / "Dockerfile"
    if tdf.is_file() and not re.search(r"pip install[^\n]*pytest==8\.4\.1[^\n]*pytest-json-ctrf==0\.3\.5",
                                       tdf.read_text(encoding="utf-8")):
        fail("tests/Dockerfile must contain RUN pip install pytest==8.4.1 pytest-json-ctrf==0.3.5")
    for literal in ("--ctrf /logs/verifier/ctrf.json", "echo 1 > /logs/verifier/reward.txt",
                    "echo 0 > /logs/verifier/reward.txt"):
        if literal not in test_sh:
            fail(f"tests/test.sh must contain the literal '{literal}'")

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
