"""Build uploads/task-<id>.zip from tasks/task-<id>/ and refuse if it breaks a known rule.

usage: python tools/make_upload.py <id>          e.g.  python tools/make_upload.py 380007
       python tools/make_upload.py <id> --waive-profile   the author's explicit decision to build although the
                                                profile-likelihood check of the hidden files fails (printed)
       python tools/make_upload.py --check all  audit every task (no zip written); run it at the
                                                start of every session and after every new rule,
                                                so a rule learned on one task reaches all of them
                                                (#382876 L2 review #459298 repeated defects already
                                                fixed on #381730 and #381775)
       python tools/make_upload.py --mark-uploaded <id>  right after uploading a zip: keeps a copy of exactly
                                                what the platform holds (uploads/submitted/); every later
                                                --check re-applies the CURRENT rules to that copy and
                                                prints "PLATFORM COPY AT RISK" (#393540 L2 rejection
                                                2026-10-22: a rule learned after the upload)
       python tools/make_upload.py --mark-uploaded <id> --on YYYY-MM-DD   seed the register with the zip that
                                                WAS uploaded on that day (uploads/task-<id>.zip as it is now,
                                                stale or not) when the upload was never marked
       python tools/make_upload.py --mark-not-uploaded <id>   record that uploads/task-<id>.zip was never sent
Every zip in uploads/ must have one of these two statuses: --check ends with "UPLOAD STATUS UNKNOWN" (exit 1)
for every zip without one (#393474 L2 rejection 496983, 2026-10-27: its copy, uploaded 2026-10-21, was never
marked, so no "PLATFORM COPY AT RISK" fired while --check flagged the folder for six days and no rework was
requested; 21 of the 24 zips had no status that day).
Every refusal of a task is listed (not just the first), and --check prints "ZIP STALE" when
uploads/task-<id>.zip differs from the task folder (#382876 L2 review 2026-10-20 graded a zip built
before the duplicate-key fix). Upload only a zip just built, with neither REFUSED nor ZIP STALE.

Checks (each one comes from a validator or reviewer finding on this project):
  * only the allowed top-level entries (no authoring/, jobs/, .gitignore, stray files)
  * no __pycache__ / *.pyc / .numba (they embed local build paths)
  * no harbor-canary markers
  * task.toml carries no personal information (authors empty, author_* and
    relevant_experience empty)
  * task.toml uses the schema 1.4 NEW structure only (script validation run #90721, 2026-10-17,
    rejected the old one for #382876): turing/<kebab-name>; [metadata] exactly domain, category,
    subcategory, reward_type = "binary", source, public_overlap; network_mode in [environment],
    [agent], [verifier], [verifier.environment]; verifier cpus/memory_mb equal [environment]
  * [metadata] domain is one of the 5 fixed domains and category (or old field) one of that
    domain's 4 fixed categories (PM announcement 2026-10-17; AR blocks other values)
  * tests/test.sh protects the reward path (removes planted reward.json)
  * the instruction ends with the exact closing line for [agent].timeout_sec
  * the instruction states the grading CPUs and memory of [verifier.environment] (blocking
    Execution contract check, #381775 auto review 2026-10-15)
  * a verifier that executes submitted code has no pipes to it, ignores the output of a run with a
    non-zero exit, and the instruction says so (Reference-Object Anti-Cheat isolation, same review)
  * a verifier that executes submitted code kills the program's whole process group (os.killpg),
    deletes every runner-owned file and IPC object in a finally block (every exit path), runs it
    as a no-home runner with a fixed uid >= 10000, and the instruction states that reset exactly
    (L2 review #459733 of #381730, 2026-10-17)
  * the README has an Identifiability paragraph (Task Clarity check 4, post-eval review 2026-10-15)
  * script validation (qualityChecks, 2026-10-16): solution/ holds solve.sh plus code/data files only;
    every Dockerfile `pip install` is its own RUN line of exact name==x.y.z pins (no -r, no &&, no
    continuation); tests/Dockerfile installs pytest==8.4.1 pytest-json-ctrf==0.3.5; test.sh uses the
    literal paths --ctrf /logs/verifier/ctrf.json and echo 0/1 > /logs/verifier/reward.txt
  * no opaque executable can reach a collected artifact (#392762 L2 review 2026-10-20, Security hard
    gate "no-opaque-executable": a model imported its own estimate.py and the collected
    /root/estimator held __pycache__/estimate.cpython-311.pyc): environment/Dockerfile sets
    ENV PYTHONDONTWRITEBYTECODE=1, ENV PYTHONPYCACHEPREFIX=/tmp/pycache and ENV NUMBA_CACHE_DIR=<dir outside
    every artifact source>
"""
import os
import re
import sys
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# --waive-profile (passed by the author on the command line, never hard-coded): skip ONLY the profile-likelihood
# check of a task whose data is known to fail it, as an explicit, printed decision. Every other check still applies.
WAIVE_PROFILE = False
ALLOWED = {"environment", "solution", "tests", "instruction.md", "README.md", "task.toml"}
REQUIRED = {"environment", "solution", "tests", "instruction.md", "task.toml"}
SKIP_DIRS = {"__pycache__", ".numba", ".pytest_cache", ".ipynb_checkpoints"}
# Requires-Dist (no extras, markers true on Linux / Python 3.11) of each distribution at the version our Dockerfiles pin,
# read from the validated images; every one must be pinned as well (or come with the digest-pinned base image).
BASE_IMAGE_DISTS = {"pip", "setuptools", "wheel", "packaging"}     # python:3.11-slim@sha256:9534e5a8...
PIN_REQUIRES = {
    "pip": set(), "numpy": set(), "scipy": {"numpy"}, "pandas": {"numpy", "python-dateutil", "pytz", "tzdata"},
    "numba": {"llvmlite", "numpy"}, "llvmlite": set(), "python-dateutil": {"six"}, "six": set(), "pytz": set(),
    "tzdata": set(), "pytest": {"iniconfig", "packaging", "pluggy", "pygments"}, "pytest-json-ctrf": {"pytest"},
    "iniconfig": set(), "pluggy": set(), "pygments": set(),
}
# extensions Turing's script validation accepts in solution/ besides solve.sh
SOLUTION_EXT = set(".py .sh .r .jl .c .h .cpp .hpp .f .f90 .m .csv .tsv .json .jsonl .ndjson .npy .npz "
                   ".parquet .parq .h5 .hdf5 .fits .pkl .txt .dat .nc .mat .xyz .pdb .cif .fasta .fa "
                   ".fastq .vcf .sdf .mol2 .gz".split())
# the only allowed [metadata] domain values and their categories (PM announcement 2026-10-17)
CATEGORIES = {
    "life-sciences": ["biology", "ecology", "medicine", "neuroscience"],
    "physical-sciences": ["astronomy", "chemistry", "materials-science", "physics"],
    "earth-sciences": ["atmospheric-sciences", "environmental-sciences", "geosciences", "ocean-sciences"],
    "mathematical-sciences": ["applied-mathematics", "formal-mathematics", "operations-research", "statistics"],
    "engineering-sciences": ["chemical-engineering", "civil-engineering", "electrical-engineering",
                             "mechanical-engineering"],
}


class Refused(Exception):
    pass


# Every refusal of the task being checked. Checks do not stop at the first one: on 2026-10-20 #382876 was
# rejected (L2 review, Coverage FAIL: duplicate JSON keys) for a defect the lint already knew, because a
# first-refusal-only report showed one defect per run and hid the rest (the duplicate-key lint never ran
# on #392739/#392762 either: they stopped at the offline-probe refusal).
PROBLEMS = []


def fail(msg, fatal=False):
    """Record a refusal and continue with the other checks; fatal=True stops (later checks need what is
    missing)."""
    PROBLEMS.append(msg)
    if fatal:
        raise Refused(msg)


def main(task_id, write=True, src=None):
    auditing_copy = src is not None              # a platform copy (unpacked zip), not the task folder
    src = Path(src) if src else ROOT / "tasks" / f"task-{task_id}"
    if not src.is_dir():
        fail(f"{src} does not exist", fatal=True)
    top = {p.name for p in src.iterdir()}
    if top - ALLOWED:
        fail(f"unexpected top-level entries {sorted(top - ALLOWED)} (allowed: {sorted(ALLOWED)})")
    if REQUIRED - top:
        fail(f"missing {sorted(REQUIRED - top)}", fatal=True)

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

    # Script validation (qualityChecks run #140159 on #393490, 2026-10-23): "file(s) under environment/ are named like
    # grader truth: environment/data/dataset_1/target.json ... Fix: move grader-only data into tests/, or rename the
    # file if it really is agent input". The agent-input file defining the prediction target was renamed query.json.
    truthy = re.compile(r"target|truth|answer|expected|label|gold|solution|reference|ground", re.I)
    for p in files:
        rel = p.relative_to(src)
        if rel.parts[0] == "environment" and truthy.search(p.stem):
            fail(f"{rel.as_posix()} is named like grader truth (script validation run #140159 on #393490): rename "
                 "agent input (e.g. target.json -> query.json) or move grader-only data into tests/")

    toml = tomllib.loads((src / "task.toml").read_text(encoding="utf-8"))
    if toml.get("task", {}).get("authors"):
        fail("task.toml [task].authors must be empty (no personal information)")
    meta = toml.get("metadata", {})
    for key in ("author_name", "author_email", "author_organization", "author_profile", "relevant_experience"):
        if meta.get(key):
            fail(f"task.toml [metadata].{key} must be empty (no personal information)")

    # schema 1.4 NEW structure only. The 2026-10-17 PM note said in-progress tasks could keep the old
    # structure, but the script-validation gate rejected #382876's old-structure task.toml the same
    # day (qualityChecks run #90721: "this gate accepts only the new structure"). Mirror its fix text.
    name = toml.get("task", {}).get("name", "")
    if not re.fullmatch(r"turing/[a-z0-9]+(-[a-z0-9]+)*", name):
        fail(f"task.toml [task].name '{name}' must be turing/<kebab-case-name> (the old "
             "terminal-bench-science/ structure is rejected; template docs/TASK_TOML_TEMPLATE.toml)")
    if toml.get("schema_version") != "1.4":
        fail('task.toml must start with schema_version = "1.4"')
    if "artifacts" not in toml:
        fail("task.toml: artifacts must be set at the top level")
    allowed_meta = {"domain", "category", "subcategory", "reward_type", "source", "public_overlap"}
    if set(meta) - allowed_meta:
        fail(f"task.toml [metadata] has old-structure keys {sorted(set(meta) - allowed_meta)}; the new "
             f"structure has exactly {sorted(allowed_meta)} (field -> category, subfield -> subcategory)")
    if set(toml.get("task", {})) - {"name", "description", "version", "keywords"}:
        fail(f"task.toml [task] has keys outside name/description/version/keywords: "
             f"{sorted(set(toml['task']) - {'name', 'description', 'version', 'keywords'})}")
    required = [("task", "description"), ("task", "version"), ("task", "keywords"),
                ("metadata", "domain"), ("metadata", "category"), ("metadata", "subcategory"),
                ("metadata", "source"), ("metadata", "public_overlap"),
                ("environment", "cpus"), ("environment", "memory_mb"), ("environment", "storage_mb"),
                ("agent", "timeout_sec"), ("verifier", "timeout_sec")]
    for section, key in required:
        if toml.get(section, {}).get(key) in (None, "", []):
            fail(f"task.toml [{section}].{key} is missing (docs/TASK_TOML_TEMPLATE.toml)")
    venv_t = toml.get("verifier", {}).get("environment", {})
    for want, have, label in (
            ("binary", meta.get("reward_type"), '[metadata] reward_type = "binary"'),
            ("public", toml.get("environment", {}).get("network_mode"), '[environment] network_mode = "public"'),
            ("public", toml.get("agent", {}).get("network_mode"), '[agent] network_mode = "public"'),
            ("no-network", toml.get("verifier", {}).get("network_mode"), '[verifier] network_mode = "no-network"'),
            ("separate", toml.get("verifier", {}).get("environment_mode"), '[verifier] environment_mode = "separate"'),
            ("no-network", venv_t.get("network_mode"), '[verifier.environment] network_mode = "no-network"')):
        if have != want:
            fail(f"task.toml must set {label} (got {have!r})")
    if not isinstance(toml["agent"]["timeout_sec"], int) or toml["agent"]["timeout_sec"] > 18000:
        fail("task.toml [agent] timeout_sec must be a plain integer, at most 18000")
    for key in ("cpus", "memory_mb"):
        if venv_t.get(key) != toml["environment"].get(key):
            fail(f"task.toml [verifier.environment].{key} must be set explicitly and equal [environment].{key}")

    # fixed domain -> category mapping (PM announcement 2026-10-17; AR blocks other values);
    # the old structure's field plays the role of category
    domain = meta.get("domain", "")
    category = meta.get("category") or meta.get("field", "")
    if domain not in CATEGORIES:
        fail(f"task.toml [metadata].domain '{domain}' must be one of {sorted(CATEGORIES)}")
    if category not in CATEGORIES[domain]:
        fail(f"task.toml [metadata] category/field '{category}' must be one of {CATEGORIES[domain]} "
             f"for domain {domain}")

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
    # EVERY resource cap of the grading container must be agent-visible, not only CPUs and memory:
    # #382876 failed Execution contract checks 4 and 7 (auto review 2026-10-17) for omitting
    # [verifier.environment] storage_mb = 10240 although CPUs and memory were stated.
    storage = venv.get("storage_mb")
    if storage is not None:
        st_pats = [rf"\b{int(storage)} MB of (disk|storage)", rf"\b{int(storage)} MB (disk|storage)"] + (
            [rf"\b{storage // 1024} GB of (disk|storage)"] if storage % 1024 == 0 else [])
        if not any(re.search(m, flat, re.I) for m in st_pats):
            fail(f"instruction.md must state the storage cap of [verifier.environment] ({storage} MB of disk "
                 "storage) as a per-run limit next to the CPUs and memory (Execution contract checks 4 and 7)")
    if venv.get("gpus"):
        if not re.search(rf"\b{venv['gpus']} GPUs?\b", flat):
            fail(f"instruction.md must state the {venv['gpus']} GPU(s) of [verifier.environment]")
    unknown = set(venv) - {"network_mode", "cpus", "memory_mb", "storage_mb", "gpus", "build_timeout_sec"}
    if unknown:
        fail(f"task.toml [verifier.environment] has keys {sorted(unknown)}; every resource limit there must "
             "be stated in instruction.md (extend this check before adding new keys)")
    test_code = (src / "tests" / "test_state.py").read_text(encoding="utf-8") \
        if (src / "tests" / "test_state.py").is_file() else ""
    call_t = re.search(r"^CALL_TIMEOUT_SEC\s*=\s*(\d+)", test_code, re.M)
    if call_t and not re.search(rf"\b{call_t.group(1)}[- ]seconds?\b", flat):
        fail(f"instruction.md must state the per-run time limit CALL_TIMEOUT_SEC = {call_t.group(1)} s")
    # Runtime gate (#393448 Task Data Validation AR 2026-11-11, Coverage FAIL; same defect fixed in the template by
    # cf23cf6 for #404488): with a poll loop, a run that exits inside the last watch interval (e.g. at 600.2 s) was
    # graded because the deadline was checked only when proc.wait(timeout=WATCH_SEC) raised. The exit branch must
    # refuse an exit after CALL_TIMEOUT_SEC and measure the limits once more (limits.check(final=True)).
    if "proc.wait(timeout=WATCH_SEC)" in test_code and "check(final=True)" not in test_code:
        fail("tests/test_state.py _run grades a run that exits inside the last watch interval after the time limit "
             "(Runtime gate FAIL on #393448): port the exit branch of dev/shared/verifier_template/test_state.py "
             "(refuse an exit after CALL_TIMEOUT_SEC, final limits check) and the late_exit / late_disk paths of "
             "tasks/task-393448/tests/isolation_check.py; re-run the isolation check and the verifier runs")
    # Stated tolerances must equal the test constants (CLAUDE.md "State the tolerances"; #392871 widened
    # TOL_Q95 0.40 -> 0.60 on 2026-10-19 and the check passed while the instruction still said 0.40).
    stated = {round(float(x), 9) for x in re.findall(r"(?<![\w.=])(\d+\.\d+)(?!\w|\.\d)", instruction)}   # not versions
    for name, val in re.findall(r"^(TOL_\w+)\s*=\s*(\d+\.\d+)\s*$", test_code, re.M):
        if round(float(val), 9) not in stated:
            fail(f"tests/test_state.py has {name} = {val}, but instruction.md never states {val}: the "
                 "instruction must give every tolerance exactly as the tests apply it")

    test_py = src / "tests" / "test_state.py"
    if test_py.is_file() and "subprocess" in test_py.read_text(encoding="utf-8"):
        code = test_py.read_text(encoding="utf-8")
        if re.search(r"capture_output\s*=\s*True|subprocess\.PIPE", code):
            fail("tests/test_state.py talks to the submitted program through pipes; use DEVNULL for "
                 "stdin/stdout and a root-only stderr file (see dev/shared/verifier_template/test_state.py)")
        if not re.search(r"returncode\s*(!=|==)\s*0", code):
            fail("tests/test_state.py never requires exit status 0; a crashed run must yield no output")
        if not re.search(r"exits? with (a )?status 0|exit status (of )?0", flat):
            fail('instruction.md must require exit status 0 ("The program must exit with status 0 on each run."); output of any other run is ignored')
        # L2 review #459733 of #381730 (2026-10-17): process-group kill, cleanup on every exit path,
        # nothing written outside the workdir (e.g. directly under /tmp) survives into the next run
        if not re.search(r"os\.killpg\(", code):
            fail("tests/test_state.py never kills the submitted program's process group (os.killpg); "
                 "see _stop in dev/shared/verifier_template/test_state.py")
        if not re.search(r"finally:\n(?:[ \t]+[^\n]*\n|\n)*?[ \t]+_purge_runner_state\(\)", code):
            fail("tests/test_state.py must delete every runner-owned file and IPC object in a finally "
                 "block on every exit path (_purge_runner_state, see dev/shared/verifier_template/test_state.py)")
        if re.search(r"nothing is kept between runs", flat, re.I) or not re.search(
                r"/tmp`?[^.]*\b(deleted|removed)\b|\b(deleted|removed)\b[^.]*/tmp", flat):
            fail("instruction.md must state exactly what is reset between runs, as implemented: processes "
                 "stopped and every file the run created (working directory, /tmp, anywhere) deleted "
                 "(Execution contract checks 5 and 7)")
        tdf_text = (src / "tests" / "Dockerfile").read_text(encoding="utf-8")
        for m in re.finditer(r"useradd[^\n]*", tdf_text):
            uid_m = re.search(r"--uid\s+(\d+)", m.group(0))
            if "--no-create-home" not in m.group(0) or not uid_m or int(uid_m.group(1)) < 10000:
                fail("tests/Dockerfile: create the runner with --no-create-home and a fixed uid >= 10000 "
                     "(host-mounted files carry uid 1000; the purge deletes everything the runner owns)")
        # Requirement -> verifier coverage (#381730 auto review 2026-10-17, Correctness/Coverage FAIL:
        # "instruction requires the program to run without network access, but tests/test_state.py
        # launches it without disabling network or testing that it works offline"). The reviewer reads
        # tests/, not task.toml: every grading condition the instruction states needs code there.
        # Harbor 0.24 gave the separate verifier container internet access despite network_mode =
        # "no-network" (probe reached 1.1.1.1:443, 2026-10-17), so the network must be disabled for
        # the program itself (seccomp filter in preexec_fn), and checked by a probe under the same
        # filter. Never abort grading when the container has network: that zeroes the oracle.
        # #392708 / #394683 Task Data Validation AR (2026-10-31, Correctness/Coverage FAIL): "the verifier does
        # not enforce the stated per-run CPU, memory and disk limits". Container caps alone do not count.
        if re.search(r"using at most \d+ CPUs?|\bMB of memory\b|of disk storage", flat):
            if not (re.search(r"def _sandbox\(\):[\s\S]*?sched_setaffinity[\s\S]*?RLIMIT_FSIZE", code)
                    and re.search(r"preexec_fn\s*=\s*_sandbox", code) and re.search(r"class _Limits\b", code)
                    and re.search(r"limits\.check\(\)", code) and re.search(r"def test_run_limits\(", code)):
                fail("instruction.md states per-run CPU / memory / disk limits, but tests/test_state.py does not "
                     "enforce them: copy _sandbox (preexec_fn of every runner launch), the _Limits watchdog in _run "
                     "and test_run_limits from dev/shared/verifier_template/test_state.py")
        if re.search(r"without (any )?network|no network|offline", flat, re.I):
            # preexec_fn=_sandbox (resource limits, 2026-11-01) counts when _sandbox installs the filter itself
            sandbox = re.search(r"def _sandbox\(\):(?:\n(?:[ \t][^\n]*)?)*?\n[ \t]+_disable_network\(\)", code)
            launched = re.search(r"preexec_fn\s*=\s*_disable_network", code) or (
                sandbox and re.search(r"preexec_fn\s*=\s*_sandbox", code))
            if not (launched and re.search(r"PR_SET_SECCOMP|prctl\(22", code)
                    and re.search(r"def test_\w*offline\w*\(", code)):
                fail("instruction.md requires running without network, but tests/test_state.py does not "
                     "enforce it: launch every program with preexec_fn=_disable_network (seccomp filter "
                     "refusing IPv4/IPv6 sockets) and add a test_*offline* probe test "
                     "(see dev/shared/verifier_template/test_state.py)")
            # every restriction the filter imposes is part of the execution contract (#381730 auto
            # review 2026-10-17, Execution contract check 4: "the runner's seccomp filter also makes
            # Linux io_uring unavailable ... not disclosed in the instruction")
            for marker, words in (("io_uring", r"io_uring"), ("AF_UNIX", r"AF_UNIX"), ("AF_NETLINK", r"AF_NETLINK"),
                                  ("0x40000003", r"32-bit system call")):
                if marker in code and not re.search(words, flat):
                    fail(f"tests/test_state.py's no-network filter restricts {marker}, but instruction.md does "
                         "not state it; every restriction on the program is part of the execution contract")
            # #392869 Task Data Validation AR (2026-10-19, Coverage FAIL): the instruction promises a permission
            # error for every non-local socket, but test_graded_offline accepted probe status 1 (socket created,
            # nothing answered). Accept status 0 only, and probe every stated rule (see dev/shared/verifier_template/test_state.py).
            if re.search(r"offline in \(0, 1\)", code):
                fail("tests/test_state.py's test_graded_offline accepts probe status 1 (a socket could be created), "
                     "but the instruction promises a permission error: require status 0 and probe every stated "
                     "socket/io_uring rule (copy NET_PROBE and test_graded_offline from dev/shared/verifier_template/test_state.py)")
            # #392871 Task Data Validation AR (2026-10-19, Determinism FAIL): a name lookup can be answered by a
            # hosts file or resolver cache with no network access, so counting it as "reached" is not deterministic.
            if "getaddrinfo" in code:
                fail("tests/test_state.py's offline probe does a name lookup (getaddrinfo); its result depends on "
                     "resolver/cache state (Determinism FAIL on #392871). Test only socket creation and TCP "
                     "connects to fixed public IPs (copy NET_PROBE from dev/shared/verifier_template/test_state.py)")
            # #393445 Task Data Validation AR (2026-10-20, Execution contract FAIL): the instruction promised
            # "an empty working directory" but _run created work/data with the inputs before launching.
            if re.search(r"empty working directory", instruction, re.I) and re.search(r"work\s*/\s*[\"']data[\"']", code):
                fail("instruction.md promises an empty working directory, but tests/test_state.py puts the input "
                     "data inside it (work / \"data\"): put the --data-dir in its own root-owned directory outside "
                     "the working directory (copy _run from dev/shared/verifier_template/test_state.py)")
            # #393445 Task Data Validation AR (2026-10-20, Coverage FAIL): json.loads turns -1e-324 into -0.0, which
            # passes A >= 0. Range checks must see the exact written value: parse with parse_float=decimal.Decimal.
            if "json.loads(out.read_text()" in code and "parse_float=decimal.Decimal" not in code:
                fail("tests/test_state.py parses the output with binary floats, so -1e-324 reads as -0.0 and passes a "
                     "non-negativity check (Coverage FAIL on #393445): parse with parse_float=decimal.Decimal and "
                     "range-check the exact values (copy _run/_contract from dev/shared/verifier_template/test_state.py)")
            if re.search(r"pytest\.exit\([^)]*network", code, re.S):
                fail("tests/test_state.py aborts grading when the container has network; Harbor's verifier "
                     "can have network, so this would zero the oracle. Disable it for the program instead")
        # a "must" about where temporary files go is a requirement the verifier would have to reject
        # (#392739 auto review 2026-10-18, Coverage FAIL: "instruction requires temporary files to stay
        # in the working directory or /tmp, but the verifier purges runner-owned files anywhere without
        # rejecting files written elsewhere"). State it as a permission ("can be written to").
        if re.search(r"temporary[^.]{0,80}\bmust\b|\bmust\b[^.]{0,40}temporary", flat, re.I):
            fail("instruction.md says temporary files MUST go to given places, but tests/ never rejects a run "
                 "that writes elsewhere (Coverage: requirement without a failing verifier path). Write "
                 "'temporary files can be written to the working directory ... or /tmp' instead")
        if re.search(r"unprivileged", flat, re.I) and not re.search(r"user\s*=\s*RUNNER", code):
            fail("instruction.md says the program runs as an unprivileged user, but tests/test_state.py "
                 "does not launch it with user=RUNNER")
        if re.search(r"read-only", flat, re.I) and not re.search(r"chmod\([^)]*0o5[0-5]5|0o444", code):
            fail("instruction.md says directories are read-only for the program, but tests/test_state.py "
                 "never makes them read-only")

    # Writing quality check 6 (two readings), #382838 auto review 2026-10-17: "approximately between -0.1
    # and +0.3 ... no more than about 0.15" was read as either hard bounds or soft ones. State exact bounds
    # (that the generator satisfies) and quantify vague magnitudes ("small", "low") instead.
    hedge = re.search(r"\b(approximately|roughly|nearly|small|low)\b(?!-)|\b(about|around)\s+(\$|[-+]?\d)", flat, re.I)
    if hedge:
        fail(f'instruction.md uses the hedge "{hedge.group(0)}" (Writing quality check 6: two readings). '
             "State an exact bound the generator satisfies, or quantify the claim")
    # Evaluation framing (#393540 Task Data Validation AR 2026-10-21, FAIL 4.7): the instruction must state
    # requirements on the deliverable, not describe the evaluation. Flagged: "Evaluation uses six hidden
    # datasets", "Each hidden dataset", "Every run (one per hidden dataset) has a 600-second limit", "During
    # grading, ...", "A run counts only if ...", "Scoring compares ...", "The tolerances are ...". Accepted
    # reframing: "The program must handle six additional datasets ...", "Each run ... must finish within 600
    # seconds wall-clock using at most 2 CPUs ...", "The program must exit with status 0 on each run.",
    # "Absolute error must not exceed 0.12 for ...", "All of these bounds must hold on every additional dataset."
    framing = re.search(r"\b(hidden|grading|graded|grader|scoring|scored?|evaluation|evaluated|verifier|"
                        r"tolerances?|partial credit|counts only if|checks? must pass|outcomes?|binary|"
                        r"is a failure|pass(?:es)? or fail|all-or-nothing)\b", flat, re.I)
    if framing:
        fail(f'instruction.md describes the evaluation ("{framing.group(0)}"; Evaluation framing FAIL on #393540, #392762): '
             'state requirements on the program instead ("The program must handle six additional datasets ...", '
             '"must finish within 600 seconds ...", "must exit with status 0", "Absolute error must not exceed ...")')
    # Output contract check 10 vs Evaluation framing (#393540, three ARs on 2026-10-21, each FAIL 4.7):
    #   "... there is no partial credit."                              -> framing FAIL (grading mechanics)
    #   "All of these bounds must hold on every additional dataset."   -> output contract 10 FAIL (no binary outcome)
    #   "..., and the outcome is binary: meeting only some of them is a failure." -> framing FAIL ("frames the
    #       all-bounds requirement as a binary outcome")
    # Then on #392762 (two ARs on 2026-10-21, each FAIL 4.7; the two judges pull in opposite directions):
    #   "Every additional dataset must satisfy every listed bound; satisfying only some bounds is insufficient."
    #       -> framing PASS but contract 10 FAIL ("does not state that the outcome is binary")
    #   "...; this is an all-or-nothing requirement, and satisfying only some bounds is insufficient."
    #       -> contract PASS but framing FAIL ("'all-or-nothing' frames the requirement as pass/fail mechanics")
    # Then on #393474 (AR 2026-10-21, FAIL 4.7, framing PASS):
    #   "Every listed bound must hold on every additional dataset; satisfying only some bounds is insufficient, and a
    #   single violated bound on any one dataset leaves the requirement unmet." -> contract 10 FAIL ("says every bound
    #   must hold on every dataset, but agent-visible text does not state that the scoring outcome is binary")
    # ROOT CAUSE: check 10 is the Data Quality rubric item "Pass/fail structure stated: the text tells the agent that
    # the outcome is binary and at what unit 'all requirements met' is evaluated (e.g. 'solved only if all 34
    # instances pass')". Every variant above described a REQUIREMENT ("must hold", "insufficient", "unmet") and never
    # the TASK's two-valued result; the explicit outcome words that fixed it ("binary", "all-or-nothing") are grading
    # vocabulary for the framing judge. The rubric's own form names the task result without grading words:
    # "The task is solved only if every listed bound holds on each of the six additional datasets, and it is not
    # solved otherwise; satisfying only some bounds is insufficient." Required for binary-reward tasks (all three
    # parts). Do not add more restatements (Writing quality check 1 penalises removable repetition).
    # Variant 6 then FAILED Evaluation framing on #393490 (AR 2026-10-21, 4.7, check 10 PASS): "'The task is solved
    # only if ..., and it is not solved otherwise' presents the all-datasets requirement as a pass/fail rule" (the
    # same sentence had passed both judges on #393474: the judges are not deterministic at this boundary). Variant 7
    # keeps the rubric's unit and the no-partial-credit clause but states them as a requirement, with no verdict
    # dichotomy ("otherwise"): "Solving this task requires every listed bound to hold on each of the six additional
    # datasets; satisfying only some bounds, or satisfying them on only some of the datasets, is insufficient."
    # Variant 7 is preferred; variant 6 is still accepted (it passed once and failed once).
    # Variant 7 then FAILED check 10 on #393492 (Task Data Validation AR 2026-10-22, 4.7, framing PASS): "says every
    # bound must hold on every dataset, but does not state that the outcome is binary". It names the requirement but
    # not the task's two-valued result. Variant 8 (#393492) keeps v7's requirement form and names the two states
    # without "otherwise" or grading words: "...; satisfying only some bounds, or satisfying them on only some of the
    # datasets, is insufficient and leaves the task unsolved rather than partly solved."
    v7 =re.search(r"\bSolving (this|the) task requires\b[^.:;]{0,120}\b(each|every|all)\b[^.:;]{0,60}\bdatasets?\b",
                   flat, re.I)
    # #393540 was then REJECTED at L2 review 485068 (2026-10-22, score 2) on check 10 alone: "says every dataset must
    # meet every bound, but agent-visible instructions do not state that the overall outcome is binary". It carried
    # variant 3 ("Every additional dataset must satisfy every listed bound; satisfying only some bounds is
    # insufficient."), which had PASSED check 10 in its own AR on 2026-10-21: the L2 review re-runs the QD judges, and a
    # sentence that passes once can fail on the re-run. Ledger of check-10 verdicts (all 2026-10-21/22):
    #   v3 requirement only                 pass 1, FAIL 2 (#392762 AR, #393540 L2)
    #   v5 requirement + "unmet"            FAIL 1 (#393474)
    #   v7 requirement + unit               pass 2 (#393490), FAIL 1 (#393492)
    #   v6 "solved only if / not solved otherwise"  pass 2, but Evaluation framing FAIL 1 (#393490)
    # Every check-10 FAIL is a sentence that never names the TASK's two end states; every sentence that names them has
    # passed check 10. So the gate requires variant 8 alone: v7's requirement form (framing PASS 3/3) plus the two
    # states in plain words, with no "otherwise" and no grading word. Record each new AR verdict here and in CLAUDE.md.
    # Then on #393545 (Task Data Validation AR 2026-10-22, 4.7; check 10 PASS and Evaluation framing PASS) variant 6
    # FAILED Writing quality check 1: "The padding is: 'The task is solved only if every listed bound holds on each of
    # the six additional datasets, and it is not solved otherwise; satisfying only some bounds is insufficient.' Its
    # latter two clauses repeat the first without adding a condition." Variants 3-8 all carry such restating clauses
    # ("insufficient", "unmet", "not solved otherwise", "unsolved rather than partly solved"), so each risks check 1;
    # v8 carries two. Variant 9 is the rubric example's own form and nothing else: it names the task's result
    # ("solved") and its unit ("each of the six additional datasets"), "only if" makes it two-valued, and it has no
    # "otherwise" dichotomy (framing) and no restatement (check 1):
    #   "The task is solved only if every listed bound holds on each of the six additional datasets."
    # The unit noun follows the task's own term for a dataset ("line lists" on #382876).
    v9 = re.search(r"\bThe task is solved only if\b[^.:;]{0,120}\b(each|every|all)\b[^.:;]{0,60}"
                   r"\b(datasets?|line lists?)\.", flat, re.I)
    # #393545 v2 (Task Data Validation ARs 2026-10-23): variant 9 FAILED check 10 ("does not state a binary outcome");
    # variant 10 "The task has exactly two possible results, solved and unsolved; the task is solved only if ..." passed
    # check 10 but FAILED Evaluation framing ("presents the all-bounds requirement as a solved-or-unsolved judgment"),
    # whose judge proposed: "The deliverable must meet every listed bound on each of the four additional datasets;
    # there is no intermediate outcome between solved and unsolved." Variant 11 is that rewrite with "result" for
    # "outcome" (a word that failed framing on #393540): a requirement on the deliverable that names both end states.
    v11 = re.search(r"\bThe deliverable must meet every listed bound on each of the \w+ additional (datasets?|line lists?); "
                    r"there is no intermediate result between solved and unsolved\.", flat, re.I)
    # Variant 11 then FAILED Evaluation framing on #393545 (next AR, 2026-10-23, 4.7; Output contract PASS): "there is no
    # intermediate result between solved and unsolved" frames the outcome as all-or-nothing. That judge's rewrite,
    # used verbatim as variant 12: "The deliverable must meet every listed bound on each of the four additional
    # datasets; meeting only some bounds does not satisfy the task." (requirement on the deliverable, consequence stated
    # for the task, no verdict words). Variant 12 then PASSED every dimension on #393545 (AR 2026-10-23): preferred form.
    v12 = re.search(r"\bThe deliverable must meet every listed bound on each of the \w+ additional (datasets?|line lists?); "
                    r"meeting only some bounds does not satisfy the task\.", flat, re.I)
    # L2 review 496983 of #393474 (2026-10-27, REJECTED, score 2) failed Writing quality check 1 ALONE on variant 6
    # ("its first clause specifies the required unit of success, but the rest repeats that clause without adding
    # precision"): the L2 judges give every restating clause the #393545 reading, and the copy had been uploaded on
    # 10-21, one day before that rule, and never marked. Ledger as of 2026-10-27: v12 passed every dimension (#393545
    # AR 10-23) and is the form to use; v9 (bare) FAILED check 10 once (#393545); v11 FAILED framing once.
    # Variant 12 then FAILED check 10 on #393474 (Task Data Validation AR 2026-10-27, 4.3: "says every bound must hold on
    # every dataset, but does not state that the outcome is binary"), after passing on #393545 and without a check-10
    # failure on the later ARs of #393490 and #394683. Ledger: every check-10 FAIL (v3, v5, v7, v9, v12) is a sentence
    # that never names the task's result ("solved"); every framing FAIL names a verdict dichotomy ("otherwise",
    # "solved and unsolved", "all-or-nothing", "binary"); every check-1 FAIL has a clause that adds no condition.
    # Variant 13 = the rubric example's form (v9: "The task is solved only if ...", names the result and the unit) with
    # v12's consequence clause (passed framing and check 1 on four tasks) and no dichotomy word:
    #   "The task is solved only if the deliverable meets every listed bound on each of the six additional datasets;
    #    meeting only some bounds does not satisfy the task."
    v13 = re.search(r"\bThe task is solved only if the deliverable meets every listed bound on each of the \w+ additional "
                    r"(datasets?|line lists?); meeting only some bounds does not satisfy the task\.", flat, re.I)
    # Variant 13 then FAILED Evaluation framing on #393448 (Task Data Validation AR 2026-11-11, 4.7; Output contract,
    # Writing quality and every other dimension PASS): "frames the all-bounds requirement as a condition for solving
    # the task", after passing framing on #404404 and #404510. The judge's rewrite, used verbatim as variant 14:
    #   "The deliverable must meet every listed bound on each of the six additional datasets, not just a subset of
    #    those bounds."
    # (v12's requirement form; v12 passed every dimension on #393545 and later ARs, failed check 10 once on #393474).
    # The judges are not deterministic: when one flags the sentence, use that judge's own rewrite.
    v14 = re.search(r"\bThe deliverable must meet every listed bound on each of the \w+ additional "
                    r"(datasets?|line lists?), not just a subset of those bounds\.", flat, re.I)
    # Variant 13 FAILED Evaluation framing a second time on #392708 (Task Data Validation AR 2026-11-10, 4.7; every
    # other dimension PASS, Output contract included): "instruction.md:27 frames the requirement as a condition for
    # solving the task". That judge's rewrite, used verbatim as variant 15 (requirement form, as v12 / v14):
    #   "The deliverable must meet every listed bound on each of the six additional datasets; meeting only some bounds
    #    is insufficient."
    # Its "only some ... is insufficient" clause is the whole consequence of a requirement sentence, not a restatement
    # of a result sentence (the check-1 padding of #393545 / #393474 followed "The task is solved only if ..."), so the
    # padding test below exempts it. Ledger: v13 FAILED framing twice (#393448, #392708) after passing on #404404 and
    # #404510: refused from now on, so every task carrying it shows up in --check all.
    v15 = re.search(r"\bThe deliverable must meet every listed bound on each of the \w+ additional "
                    r"(datasets?|line lists?); meeting only some bounds is insufficient\.", flat, re.I)
    if toml.get("metadata", {}).get("reward_type") == "binary" and v13 and not v15:
        fail('instruction.md uses variant 13 of the pass/fail sentence ("The task is solved only if the deliverable '
             'meets ..."), which FAILED Evaluation framing twice ("frames the requirement as a condition for solving '
             'the task": #393448 AR 2026-11-11, #392708 AR 2026-11-10): replace it with variant 15, the judge\'s own '
             'rewrite: "The deliverable must meet every listed bound on each of the six additional datasets; meeting '
             'only some bounds is insufficient." (adapt the dataset count and noun)')
    # Grading mechanics, #392762 (Task Data Validation AR 2026-11-11, 4.7; every other dimension PASS): the accuracy
    # paragraph's lead-in "The entries of the submitted branching_matrix are compared with those of $ A $, its spectral
    # radius with the spectral radius of $ A $, and the two fractions with the true realised shares" FAILED Evaluation
    # framing ("describes comparison used to judge the work rather than a requirement on the deliverable"). The judge's
    # rewrite, used verbatim in #392762 v1.0.1: "The submitted branching_matrix entries must approximate those of $ A $,
    # its spectral radius must approximate the spectral radius of $ A $, and the two fractions must approximate the true
    # realised shares in each additional dataset." State what the output must approximate, never how it is compared.
    # (#392869's "Errors are taken against the true P, F and R" passed framing; it is the same kind of sentence.)
    compared = re.search(r"[^.]*\b(?:is|are) (?:compared|checked|matched|measured) (?:with|against|to)\b[^.]*\.", flat, re.I)
    if compared:
        fail(f'instruction.md describes how the output is compared ("{compared.group(0).strip()[:110]}"): Evaluation '
             'framing FAIL on #392762 (AR 2026-11-11, "describes comparison used to judge the work"); state what the '
             'deliverable must approximate instead, e.g. "The submitted `branching_matrix` entries must approximate '
             'those of $ A $, ... and the two fractions must approximate the true realised shares in each additional '
             'dataset." (the judge\'s own rewrite)')
    v9 = v9 or v11 or v12 or v13 or v14 or v15
    padding = re.search(r"\b(only some\b[^.;]{0,80}\b(is|are) insufficient|not solved otherwise|"
                        r"unsolved rather than partly solved|leaves the requirement unmet)\b", flat, re.I)
    if v15 and padding and padding.group(0).lower().startswith("only some") and not re.search(
            r"\bThe task is solved only if\b", flat, re.I):
        padding = None                   # variant 15's own consequence clause, not a restating clause
    if toml.get("metadata", {}).get("reward_type") == "binary" and (not v9 or padding):
        fail('instruction.md must state the task\'s two-valued result in the rubric\'s form and nothing more (check 10 '
             'FAIL on #392762, #393474, #393492 for requirement-only sentences; Evaluation framing FAIL on #393490 for '
             '"not solved otherwise"; Writing quality check 1 FAIL on #393545 for restating clauses'
             + (f', found "{padding.group(0)}"' if padding else '') + '; L2 rejection 496983 of #393474 for '
             'variant 6; check 10 FAIL on #393474 AR 2026-10-27 for variant 12): end the accuracy paragraph with "The '
             'deliverable must meet every listed bound on each of the six additional datasets; meeting only some '
             'bounds is insufficient." (variant 15, the framing judge\'s own rewrite on #392708; adapt the dataset '
             'count and noun; never "The task is solved only if", "all-or-nothing", "binary", "outcome", "is a '
             'failure", "pass or fail", "otherwise" or "partial credit")')
    # Writing quality check 1 (removable scenario repetition), #382828 Task Data Validation 2026-10-19: "Each
    # involves a plant nursery whose irrigation supply carried a waterborne pathogen" restated the objective.
    # Every sentence must add a contract fact; the data section lists files, not the story again.
    story = re.search(r"\bEach (?:\w+ ){0,2}involves\b[^.]*\.", flat)
    if story:
        fail(f'instruction.md restates the scenario ("{story.group(0)[:90]}"): Writing quality check 1 fails '
             "removable scenario repetition. Delete it; state each scenario fact once, where the contract needs it")
    # L2 review 496581 of #381774 (2026-10-27, REJECTED): "The data can also contain occasional price jumps" was
    # "removable repetition of the earlier 'together with occasional price jumps'". The folder's rewrite, "The data
    # can also contain the price jumps described above.", only points back at the earlier sentence: still padding.
    # A sentence that says "also" and refers to something "described/mentioned above" adds no contract fact.
    back = re.search(r"[^.!?]*\balso\b[^.!?]*\b(described|mentioned|stated|defined|noted|given|introduced)"
                     r" (above|earlier|before)\b[^.!?]*[.!?]", flat, re.I)
    if back:
        fail(f'instruction.md has a pointer-back restatement ("{back.group(0).strip()[:90]}"): Writing quality '
             "check 1 (L2 rejection 496581 of #381774). Delete it; a sentence that only refers to an earlier one is "
             "removable repetition")
    # #404404 L2 review 2026-11-14 (REJECTED, 4.67, Writing quality check 1 FAIL): "The instruments are three related
    # tokens quoted against the same currency on one venue that never closes and does not publish which side of a trade
    # was the aggressor; the record comes from a data vendor's history of that venue." -> "this entire backstory
    # sentence is removable without losing a contract requirement". Market / venue / vendor story carries no contract
    # fact: the record's start, end and completeness already say the process runs without closures. Story goes in the
    # README's Physical premise. (Same family: #393448's "Seet calls are high, thin alarm calls ...".)
    # Refused: a sentence after the opening one that tells such story and carries no number, code token or math (the
    # failed shape). Not refused (judges passed them, but a strict one may not; audit by reading): a story clause
    # inside the opening objective sentence, or a sentence that also carries contract numbers ("Each contains the
    # trades of three instruments on one exchange that trades around the clock, over 30 consecutive days.").
    body = "\n".join(ln for ln in instruction.splitlines() if not ln.lstrip().startswith("#"))
    sentences = re.findall(r"[^.!?]+[.!?]", re.sub(r"\s+", " ", body))
    venue = next((s.strip() for s in sentences[1:]
                  if re.search(r"\b(venue|exchange|vendor|market)s?\b.*\b(never clos\w*|around the clock|24/7|"
                               r"24 hours a day|does not publish|history of)\b", s, re.I)
                  and not re.search(r"[0-9`$]", s)), None)
    if venue:
        fail(f'instruction.md has a market / venue backstory sentence ("{venue[:110]}"): Writing '
             "quality check 1 FAIL on #404404 (L2 review 2026-11-14: 'this entire backstory sentence is removable "
             "without losing a contract requirement'). Delete it, or reduce it to the contract fact it carries (e.g. "
             "'`trades.csv` lists every trade between `start` and `end`'); move the story to the README")
    # #392762 L2 review 2026-11-14 (REJECTED, 4.67, Scientific validity check 10 Physical premise FAIL): "three pairs of
    # the same thin token on one venue are assigned mutually independent activity levels. Shared token news and
    # venue-wide liquidity normally induce positively correlated activity; the task supplies no mechanism removing that
    # common driver. Treating it as cross-excitation instead can change the graded branching matrix." Instruments of
    # one venue (and species of one habitat, types of one plant) share drivers: news, volatility, liquidity, weather,
    # time of day. Fix (#392762 v1.1.0): a stated common factor, L_i(t) = C(t) D_i(t) with C shared and the D_i one
    # law, generated with a cross-instrument correlation of log levels and modelled by the reference; the old
    # independent-level reference becomes a control. Refused: a sentence stating that the levels of the units are
    # mutually independent while the instruction names no common factor.
    indep_lv = next((s.strip() for s in sentences
                     if (re.search(r"\blevels\b[^.;]*\bindependent\b", s, re.I)
                         and re.search(r"\b(instruments?|species|types|pairs|sectors|regions|three|thirty)\b", s, re.I)
                         or re.search(r"L_0 \$, \$ L_1 \$ and \$ L_2 \$ are mutually independent", s))), None)
    if indep_lv and not re.search(r"\bcommon factor\b", flat, re.I):
        fail(f'instruction.md makes the activity levels of different units mutually independent ("{indep_lv[:110]}"): '
             "Physical premise FAIL on #392762 (L2 review 2026-11-14: 'Shared token news and venue-wide liquidity "
             "normally induce positively correlated activity; the task supplies no mechanism removing that common "
             "driver'). Give the levels a stated common factor (L_i = C D_i, tasks/task-392762), generate it with a "
             "positive cross-unit correlation, model it in the reference and grade the independent-level fit as a "
             "control; or justify independence for the story in the README Physical premise table with a citation")
    # Coverage (input domain), #404444 Task Data Validation auto review 2026-11-01 (score 4.7, FAIL): "The stated
    # family permits the co-evoked law to depend on the exogenous species, but every graded specification uses one
    # count and delay law for all three ... a solver that assumes those laws are species-independent can score 1".
    # #393534's sentence "this law may depend on the species of the exogenous call" (copied into its siblings) states a
    # freedom the generators never exercise (one count law and one delay law per dataset; only the species mix
    # depends on the exogenous species). State exactly what varies: see tasks/task-404444/instruction.md.
    wide = re.search(r"follow an unspecified law[^.]*;\s*within a dataset this law may depend on the (species|region|"
                     r"instrument|type)[^.]*\.", flat)
    if wide:
        fail('instruction.md lets one "unspecified law" of a cluster (number, types, delays) depend on the type of the '
             f'triggering event ("{wide.group(0)[:90]}"), but the generators of this family use one count law and one '
             "delay law per dataset (only the type mix depends on the trigger): Coverage input-domain FAIL on #404444 "
             "(2026-11-01). State which parts may depend on the trigger and which are one law per dataset, and their "
             "independence, as in tasks/task-404444/instruction.md; or vary them in the hidden data and the oracle")
    # Coverage (boundary), #382838 Task Data Validation auto review 2026-10-18: json.loads keeps the last of
    # duplicate keys, so {"median": 5, "median": 5, "q95": 10} passed an exact-two-keys contract. The output
    # must be parsed with an object_pairs_hook that rejects repeated keys (_no_duplicate_keys).
    # Checked per call: every json.load(s) of anything but the verifier's own ground truth needs the hook.
    unhooked = [m.group(0) for m in re.finditer(r"json\.loads?\((?:[^()]|\([^()]*\))*\)", code)
                if "ground_truth" not in m.group(0) and "object_pairs_hook=_no_duplicate_keys" not in m.group(0)]
    if unhooked or "def _no_duplicate_keys" not in code:
        fail("tests/test_state.py parses the program's output with plain json.loads, which silently accepts "
             "duplicate keys ({\"median\": 5, \"median\": 5, ...}); parse with object_pairs_hook=_no_duplicate_keys "
             "(see dev/shared/verifier_template/test_state.py) and add a duplicate_key control (expected 0)")
    # Coverage, #382838 Task Data Validation auto review 2026-10-19: "the program must not depend on files outside
    # /root/estimator/ and --data-dir" has no verifier path that fails a violation (reading /etc/os-release passes).
    # Do not state it; "the entire directory is collected" already says what reaches grading.
    if re.search(r"depend on (any )?files? outside", flat, re.I):
        fail('instruction.md says the program "must not depend on files outside" the estimator and data directories, '
             "but no test can enforce it (Coverage). Remove the clause; the collected directory is already stated")
    # Requirement Coverage, #382838 post-eval auto review 2026-10-18: "temporary files must go in the working
    # directory or /tmp" is a location rule no test enforces (a file in /var/tmp is silently purged and the run
    # passes). State it as a permission ("may be written ... or anywhere else the unprivileged user can write").
    temp = re.search(r"[^.]*\btemporary\b[^.]*\bmust\b[^.]*\.|[^.]*\bmust\b[^.]*\b(written|go|stored)\b[^.]*/tmp[^.]*\.",
                     flat, re.I)
    if temp:
        fail(f'instruction.md restricts where temporary files may go ("{temp.group(0).strip()[:90]}"), but no test '
             "enforces it (Requirement Coverage). Make it a permission, e.g. \"temporary files may be written in the "
             "working directory, in `/tmp` or anywhere else the unprivileged user can write\"")
    # Task Clarity (Conventions), #382838 post-eval auto review 2026-10-18: "its log-growth rate stays in
    # [-0.1, 0.3] and any two of its values ... differ by at most 0.15" -- "its" could be the rate or the
    # intensity; GPT-6 capped the rate at 0.15 and failed the one file that needed more. Name the quantity.
    if re.search(r"\bany two of its values\b|\bits values\b[^.]*\bdiffer\b", flat, re.I):
        fail('instruction.md says "its values ... differ"; the pronoun has two referents (Task Clarity). Name the '
             "quantity or write the bound as math, e.g. $ |r(t) - r(s)| \\le 0.15 $ whenever $ |t - s| \\le 7 $")
    # Writing quality checks 1, 6, 7, #392871 auto review 2026-10-18: "# Task Instructions" is an unnecessary
    # heading; "their difference in absolute value" reads as |a - b| or |a| - |b|; "`claim` − `failure`" is a
    # subtraction in prose. Use a descriptive title or none, write bounds and arithmetic as $ ... $ math.
    if re.match(r"\s*#\s*(task\s+)?instructions?\s*$", instruction.split("\n", 1)[0], re.I):
        fail('instruction.md starts with the generic heading "# Task Instructions" (Writing quality check 1); '
             "drop it or use a descriptive title")
    if re.search(r"\bdifference in absolute value\b|\babsolute value of (the|their) difference\b", flat, re.I):
        fail('instruction.md says "difference in absolute value" (Writing quality check 6: |a - b| or |a| - |b|); '
             "write the bound as math, e.g. $ |r(t) - r(s)| \\le 0.15 $ whenever $ |t - s| \\le 7 $")
    if re.search(r"`[^`]+`\s*[−+*/×-]\s*`[^`]+`", instruction):
        fail("instruction.md writes arithmetic between code spans in prose (Writing quality check 7); "
             "use $ \\text{a} - \\text{b} $")
    # Requirement Coverage, #392871 post-eval auto review 2026-10-19: "use only the standard library and
    # numpy, scipy, pandas, numba" was not enforced; the verifier image also holds pytest & co, so an
    # estimator importing pytest passed. Launch every program under the allowlist guard (sitecustomize via
    # PYTHONPATH) and probe it (see ALLOWLIST_GUARD / test_package_allowlist in dev/shared/verifier_template/test_state.py).
    if re.search(r"standard library", flat, re.I) and re.search(r"\bonly\b|available packages", flat, re.I) \
            and not ("ALLOWLIST_GUARD" in code and "def test_package_allowlist" in code):
        fail("instruction.md restricts the usable packages, but tests/test_state.py does not enforce it (the "
             "verifier image also has pytest, pip, setuptools, ...): launch every program under ALLOWLIST_GUARD "
             "and add test_package_allowlist (copy from dev/shared/verifier_template/test_state.py), plus the "
             "unlisted_package / direct_dependency controls (expected 0)")
    # Test Accuracy, #404444 Pass@1 Reward Validation AR 2026-11-10 (FAIL 4.5): "submitted code can launch python3 -S,
    # add the installed site-packages path, and import an otherwise forbidden package". An in-process guard
    # (sitecustomize) can always be skipped (-S, -I, meta_path edits, file-path loaders). The enforcement must be the
    # kernel: tests/isolate_packages.py moves every non-permitted distribution into a root-only directory at image
    # build, the probe tries the bypasses, and the instruction names the dependencies the permitted packages need
    # (they must stay readable, so their direct use cannot be refused and is permitted).
    if re.search(r"standard library", flat, re.I) and re.search(r"\bonly\b|available packages", flat, re.I):
        dockerfile = (src / "tests" / "Dockerfile").read_text(encoding="utf-8") if (src / "tests" / "Dockerfile").is_file() else ""
        if not ((src / "tests" / "isolate_packages.py").is_file()
                and "RUN python3 /tests/isolate_packages.py" in dockerfile
                and "ENV PYTHONPATH=/opt/verifier-site" in dockerfile
                and "export PYTHONPATH=/opt/verifier-site" in (src / "tests" / "test.sh").read_text(encoding="utf-8")
                and "_hidden_packages" in code and '["-S"], ["-I"]' in code):
            fail("the package rule is enforced only inside the program's process (Test Accuracy FAIL on #404444, "
                 "2026-11-10: python3 -S bypassed sitecustomize and imported pytest). Copy isolate_packages.py, "
                 "Dockerfile, test.sh and the allowlist block of test_state.py from dev/shared/verifier_template/, and "
                 "add the site_bypass / isolated_bypass / guard_strip / ensurepip_wheel controls (expected 0)")
        if "python-dateutil" in code and "`python-dateutil`" not in instruction:
            fail("the verifier permits the dependencies of numpy/scipy/pandas/numba (they must stay readable), but "
                 "instruction.md does not name them: add 'together with the packages these four install as their "
                 "own dependencies (`llvmlite`, `python-dateutil`, `six`, `pytz`, and `tzdata`)' (#404444, 2026-11-10)")
    # Writing quality check 6 (two readings), #381730 auto review 2026-10-17: "independent of event
    # arrivals" cannot hold for a level that drives the arrival rate; say "not influenced by the events"
    # #393448 AR 2026-11-11 (check 6 FAIL): "they are independent of every call" for events that start seet calls
    if re.search(r"independent of (the |every |all )?(events?|arrivals?|calls?)\b", flat, re.I):
        fail('instruction.md says something is "independent of" the events/arrivals it drives; that has two '
             'readings (Writing quality check 6). Say it is "not influenced by the events" (exogenous)')
    # #393448 AR 2026-11-11 (check 6 FAIL): "Each call's peak frequency is drawn independently of its time, its cause and
    # every other call" after laws that differ by cause: unconditional or conditional on the cause? State it conditionally.
    if re.search(r"independent(ly)? of (its |the call's |their )?(time, )?(its |their )?(cause|kind|type|class)\b", flat, re.I):
        fail('instruction.md says a mark is independent of its cause/kind while its law depends on that cause/kind: two '
             'readings (Writing quality check 6). Write "Conditional on <the category>, ... is drawn from the '
             'corresponding law, independently of <exact list>"')
    # Coverage check 2, input domain (#393448 Task Data Validation AR 2026-11-11, FAIL): every dataset drew a seet call's
    # caller and its label from the same probabilities and the oracle used the label for the caller, but the instruction
    # left that relation free ("a solver making that unstated assumption can score 1 without being tested"). A parameter
    # scan does not see such RELATIONS (two draws from one law, one law for two kinds of event, a shared factor, an
    # independence). Required: dev/task-<id>/invariant_ledger.txt listing every relation and invariant the generator
    # fixes, where instruction.md states it and whether the oracle relies on it, ending with the line ALL STATED
    # (template dev/task-393448/invariant_ledger.txt; parameter scan: python dev/shared/invariant_audit.py tasks/task-<id>).
    ledger = ROOT / "dev" / f"task-{task_id}" / "invariant_ledger.txt"
    if not ledger.is_file() or not ledger.read_text(encoding="utf-8").rstrip().endswith("ALL STATED"):
        fail(f"dev/task-{task_id}/invariant_ledger.txt missing or not ending in 'ALL STATED': list every relation the "
             "generator fixes for all datasets (two draws from one law, one law for two kinds of call, shared factors, "
             "independences, constants) with the instruction sentence that states it; state or vary each one (Coverage "
             "input-domain FAIL on #393448: caller and label drawn from the same law, unstated, used by the oracle). "
             "Run python dev/shared/invariant_audit.py tasks/task-<id>; template dev/task-393448/invariant_ledger.txt")
    # unfinished drafts (#390027's README shipped "VERIFICATION_PLACEHOLDER" in the 2026-10-16 zip)
    # #393490 v2 shipped "TOLERANCE_RULE" in the tests/test_state.py docstring (found 2026-10-22): scan every text file
    # of the upload that a reviewer reads, and the *_RULE form too.
    placeholder = re.compile(r"\b[A-Z][A-Z0-9]*_(?:PLACEHOLDER|PARAGRAPH|SENTENCE|TABLE|TODO|RULE)\b|\bPLACEHOLDER\b"
                             r"|\bTODO\b|\bTBD\b")
    docs = ["README.md", "instruction.md", "task.toml"] + [str(p.relative_to(src)).replace("\\", "/") for p in files
                                                           if p.suffix in (".py", ".sh") and "data" not in p.parts]
    for doc in docs:
        if (src / doc).is_file():
            left = placeholder.findall((src / doc).read_text(encoding="utf-8", errors="replace"))
            if left:
                fail(f"{doc} still contains unfinished placeholders: {sorted(set(left))}")
    # Writing quality check 7 (#404499 Task Data Validation AR 2026-11-11, FAIL 4.3): "The inline formula
    # '$ (i + 1) \u0008mod 3 $' contains an ASCII backspace control character before mod". A Python edit wrote "\bmod"
    # in a non-raw string, which is a backspace plus "mod". No text file of the task may hold a control character
    # other than newline, tab or carriage return; write LaTeX into files with raw strings or the Edit tool.
    for doc in docs:
        if (src / doc).is_file():
            txt = (src / doc).read_text(encoding="utf-8", errors="replace")
            ctl = sorted({f"U+{ord(c):04X}" for c in txt if ord(c) < 32 and c not in "\n\t\r" or ord(c) == 127})
            if ctl:
                fail(f"{doc} contains control characters {ctl} (Writing quality check 7 FAIL on #404499: a backspace "
                     "from '\\b' in a non-raw Python string corrupted '\\bmod'); remove them")
    # Threshold rationale (#393490 Task Data Validation AR 2026-10-22, Correctness/Coverage FAIL 4.7): "the Verification
    # section says the tests use 0.06/0.08 (README.md:127-130). The tests instead use 0.08/0.10". The README's bounds
    # were copied from v1 and only the calibration paragraph was updated. Every bound the README writes as a code span
    # with <= / ≤ must equal a TOL_* constant of tests/test_state.py, and every constant must appear in the README.
    if (src / "README.md").is_file() and test_code:
        readme_txt = (src / "README.md").read_text(encoding="utf-8")
        tols = {round(float(v), 9) for _, v in re.findall(r"^(TOL_\w+)\s*=\s*(\d+\.\d+)\s*$", test_code, re.M)}
        if tols:
            stated = re.findall(r"`[^`\n]*?(?:≤|<=)\s*(\d+(?:\.\d+)?)\s*`", readme_txt)
            wrong = sorted({x for x in stated if round(float(x), 9) not in tols})
            if wrong:
                fail(f"README.md states bound(s) {wrong} in code spans, but tests/test_state.py uses {sorted(tols)}: "
                     "the README must describe the uploaded verifier (Threshold rationale FAIL on #393490)")
            readme_nums = {round(float(x), 9) for x in re.findall(r"(?<![\w.])(\d+\.\d+)(?![\w.]*\d)", readme_txt)}
            missing = sorted(t for t in tols if t not in readme_nums)
            if missing:
                fail(f"README.md never states the tolerance(s) {missing} that tests/test_state.py applies")

    # Writing quality check 7(d), #381774 auto review: equations written as code spans
    # (`sigma_t = c * s(time of day) * exp(X_t)`) must be $ ... $ / $$ math; code spans are for paths,
    # names, commands and literal code only.
    spans = instruction.split("`")[1::2]
    mathy = re.compile(r"\\[a-zA-Z]+|\^|_\{|\b(sigma|kappa|eta|theta|lambda|exp)\b|[A-Za-z]_t\b|\s[=<>]\s"
                       r"|\b[A-Za-z]\s*[<>]=?\s*\d")
    bad = [sp for sp in spans if mathy.search(sp) and not sp.startswith(("python3 ", "/"))]
    if bad:
        fail(f"instruction.md writes math as code spans ({bad[0][:50]!r}); use $ ... $ (Writing quality 7d)")
    # Writing quality check 7 (#393490 Task Data Validation AR 2026-10-25, FAIL 4.3): "The display equation begins
    # immediately after 'follows the Itô equation' and is followed immediately by 'at the trace's force $ F $'; the $$
    # block lacks the required blank lines around it." Every $$ display block needs a blank line before its opening $$
    # and after its closing $$ (start or end of the file also counts).
    ilines = instruction.split("\n")
    opened = None
    for i, line in enumerate(ilines):
        st = line.strip()
        if not st.startswith("$$"):
            continue
        single = len(st) > 2 and st.endswith("$$")
        if opened is None:
            if i > 0 and ilines[i - 1].strip():
                fail(f"instruction.md line {i + 1}: a $$ display block must be preceded by a blank line (Writing quality "
                     "check 7 FAIL on #393490)")
            if not single:
                opened = i
                continue
        opened = None
        if i + 1 < len(ilines) and ilines[i + 1].strip():
            fail(f"instruction.md line {i + 1}: a $$ display block must be followed by a blank line (Writing quality "
                 "check 7 FAIL on #393490)")
    # Writing quality check 7 (#393540 Task Data Validation AR 2026-10-21, FAIL 4.7): "Code-like identifiers lack
    # backticks in 'a local AF_UNIX or AF_NETLINK socket fails with a permission error, and so do io_uring ...'".
    # The judge quotes plain text (backticks stripped), and flagged a sentence whose identifiers WERE backticked
    # but where generic words stood for API names ("creating any socket", "io_uring", "a permission error").
    # Name the exact API (`socket()`, `io_uring_setup()`, `EACCES`, `PermissionError`) in backticks, and leave no
    # code-like token outside backticks or $ ... $: snake_case, ALLCAPS, call(), --flag, /path, $VAR, file names,
    # camelCase / CamelCase.
    plain = re.sub(r"`[^`]*`", " ", re.sub(r"\$\$.*?\$\$", " ", re.sub(r"```.*?```", " ", instruction, flags=re.S), flags=re.S))
    plain = re.sub(r"\$[^$\n]+\$", " ", plain)
    codelike = re.compile(r"(?<![\w`])([A-Za-z]\w*_\w+|[A-Z]{2,}\d*\b|\w+\(\)|--[a-z][\w-]*|/[\w.$-]+(?:/[\w.$-]+)+"
                          r"|\$[A-Z_]{2,}|\w+\.(?:py|csv|json|txt|sh|toml|md)\b|[a-z]+[A-Z]\w*|[A-Z][a-z]+[A-Z]\w*)")
    plain_words = {"JSON", "CSV", "CPU", "CPUs", "MB", "GB", "TCP", "UDP", "DNS", "IPv4", "IPv6", "API", "ID", "OK"}
    loose = sorted({m.group(1) for m in codelike.finditer(plain) if m.group(1) not in plain_words})
    if loose:
        fail(f"instruction.md has code-like tokens outside backticks or $ ... $ (Writing quality check 7 FAIL on "
             f"#393540): {loose[:8]}; put identifiers, calls, errno names, paths and file names in backticks and "
             "math in $ ... $")
    # The network/sandbox sentence names exact APIs, never generic words for them (same review): write
    # "the `socket` system call fails with the permission error `EACCES` (`PermissionError` in Python) for every
    # address family other than the local `AF_UNIX` and `AF_NETLINK`, and so do the `io_uring_setup` system call
    # and every 32-bit system call (`i386`)".
    if re.search(r"AF_UNIX", instruction) and not re.search(r"`socket` system call", instruction):
        fail("instruction.md describes the socket restriction without naming the `socket` system call (Writing quality "
             "check 7 FAIL on #393540): name the exact calls and errno in backticks, see tasks/task-404444/instruction.md")
    # Writing quality check 7 (#404444 Task Data Validation AR 2026-11-10, FAIL 4.7): "The code identifiers 'socket()'
    # and 'io_uring_setup()' appear outside backticks ... in the instruction, those two identifiers are actually
    # unformatted", although both WERE backticked (the same sentence passed in 18 other tasks). They were the only
    # flagged spans, and with `$HOME` and `response_matrix[i][j]` the only ones a naive regex search for the span
    # itself cannot find (the judge apparently verifies by pattern search: `socket()` as a regex matches "`socket`").
    # No code span may contain a regex metacharacter: name calls without "()", variables without "$", and describe
    # indices in words or $ ... $ math.
    meta_spans = sorted({sp for sp in re.findall(r"`([^`\n]+)`", re.sub(r"```.*?```", " ", instruction, flags=re.S))
                         if set(sp) & set("()[]{}$^*+?|\\")})
    if meta_spans:
        fail(f"instruction.md code spans contain regex metacharacters (Writing quality check 7 FAIL on #404444: "
             f"backticked `socket()` / `io_uring_setup()` judged unformatted): {meta_spans[:6]}; write "
             "'the `socket` system call', 'the `HOME` environment variable', 'entry $ j $ of inner list $ i $'")
    # Genuine solution, #381774 auto review: "return best[1] if best else 0.25" is a hard-coded output
    # fallback; any constant answer path in the oracle fails the check. Compute it, or fail loudly.
    fallback = re.compile(r"\bif\s+(not\s+)?[A-Za-z_]\w*(\s+is\s+(not\s+)?None)?\s+else\s+[-+]?\d*\.\d+")
    for py in sorted((src / "solution").glob("*.py")):
        for i, line in enumerate(py.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if fallback.search(line):
                fail(f"{py.relative_to(src)}:{i} has a constant output fallback ({line.strip()[:60]}); the oracle "
                     "must compute every answer from the input (Genuine solution)")
    # Threshold rationale (#392739 auto review 2026-10-18): the README's real-verifier controls table must
    # contain a structurally independent correct implementation scored as passing (Expected 1, Reward 1)
    if (src / "README.md").is_file() and test_py.is_file() and "subprocess" in test_py.read_text(encoding="utf-8"):
        rows = [l for l in (src / "README.md").read_text(encoding="utf-8").splitlines() if l.startswith("|")]
        if not any("independent" in l.lower() and re.search(r"\|\s*1\s*\|\s*1\s*\|", l) for l in rows):
            fail("README.md controls table has no structurally independent correct implementation scored as "
                 "passing (a row containing 'independent' with Expected 1 | Reward 1); see REVIEW_CHECKS C2.3a")
    # Threshold rationale (#393545 Task Data Validation AR 2026-10-22, Correctness/Coverage FAIL): the README's
    # Verification list still said "|estimate / truth - 1| <= 0.15" after TOL_TW became 0.17. Every bound the README
    # states for a comparison (a line with "estimate" and "<= x" / "≤ x") must equal a TOL_* constant of the tests.
    if (src / "README.md").is_file() and test_code:
        tol_vals = {round(float(v), 9) for _, v in re.findall(r"^(TOL_\w+)\s*=\s*(\d+\.\d+)\s*$", test_code, re.M)}
        for i, line in enumerate((src / "README.md").read_text(encoding="utf-8").splitlines(), 1):
            if "estimate" in line:
                for v in re.findall(r"(?:≤|<=)\s*(\d+\.\d+)", line):
                    if tol_vals and round(float(v), 9) not in tol_vals:
                        fail(f"README.md:{i} states the bound {v}, but tests/test_state.py's tolerances are "
                             f"{sorted(tol_vals)}: the Verification description contradicts the test (#393545 AR)")
    readme = src / "README.md"
    if readme.is_file() and "Identifiability" not in readme.read_text(encoding="utf-8"):
        fail("README.md has no Identifiability paragraph: state the restrictions that identify the scored "
             "quantity, the bound they imply and the evidence (Task Clarity check 4, #381775 post-eval review)")
    # Finite-sample identifiability of every hidden file (#392871 Test Accuracy FAIL x2, 2026-10-19): tasks of the
    # latent-period family ship an identifiability programme; they must also ship the profile likelihood of the
    # scored quantiles on the real hidden files (dev/shared/profile_quantiles.py) with every boundary >= 3.0 units.
    # Hawkes-family tasks scored on functions of the branching matrix ship profile_scored.txt instead
    # (the reference's fit with each scored quantity pinned at truth +- tolerance).
    ev = src / "solution" / "evidence"
    if (ev / "identifiability.py").is_file() and WAIVE_PROFILE:
        print(f"{task_id}: WAIVED by the author (--waive-profile): profile-likelihood check of the hidden files")
    elif (ev / "identifiability.py").is_file():
        recs = [ev / n for n in ("profile_quantiles.txt", "profile_scored.txt") if (ev / n).is_file()]
        if not any("ALL FILES PASS" in p.read_text(encoding="utf-8") for p in recs):
            fail("solution/evidence/profile_quantiles.txt (latency quantiles: dev/shared/profile_quantiles.py) or "
                 "profile_scored.txt (functions of a branching matrix: the reference's fit with each scored quantity pinned) "
                 "missing or not 'ALL FILES PASS': run it on the final hidden files at the stated tolerances; a file "
                 "whose boundary (truth +- tolerance) is within 3.0 log-likelihood units of the best fit fails Test "
                 "Accuracy (#392871); change that file's data, not the tolerance (CLAUDE.md)")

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
        pins = set()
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
                pins.add(re.sub(r"[-_.]+", "-", tok.split("==")[0].split("[")[0]).lower())
        # Every dependency is pinned too (platform oracle check of #404444, 2026-11-11: python-dateutil 4.0.0 dropped
        # six, so the platform's fresh build lacked a package the validated, cached image had and the instruction
        # names; test_package_allowlist failed in all three oracle trials). Floating dependencies make the platform's
        # image differ from the validated one.
        for name in sorted(pins):
            if name not in PIN_REQUIRES:
                fail(f"{df.relative_to(src)}: {name} is pinned but its dependencies are unknown to make_upload: add its "
                     "Requires-Dist (at the pinned version, without extras) to PIN_REQUIRES and pin each of them")
                continue
            for dep in sorted(PIN_REQUIRES[name] - pins - BASE_IMAGE_DISTS):
                fail(f"{df.relative_to(src)}: {name} depends on {dep}, which is not pinned: pin it at the version of "
                     "the validated image (an unpinned dependency resolves to whatever is newest when the platform "
                     "builds the image; python-dateutil 4.0.0 dropped six, failing #404444's oracle check 2026-11-11)")
    # Security hard gate "no-opaque-executable" (#392762 L2 review, 2026-10-20): the platform sweeps the
    # collected artifacts of every eval run; a model that imported its own estimate.py left
    # /root/estimator/__pycache__/estimate.cpython-311.pyc, and Numba's cache=True writes .nbi/.nbc
    # binaries to the same place. The agent image must not write either into an artifact directory.
    edf = src / "environment" / "Dockerfile"
    edf_text = edf.read_text(encoding="utf-8") if edf.is_file() else ""
    if not re.search(r"^ENV PYTHONDONTWRITEBYTECODE=1\s*$", edf_text, re.M):
        fail("environment/Dockerfile must set ENV PYTHONDONTWRITEBYTECODE=1 (a collected artifact holding "
             "__pycache__/*.pyc fails the Security hard gate no-opaque-executable, #392762)")
    # Second layer (#381775 L2 review 476257, 2026-10-21, same hard gate): PYTHONDONTWRITEBYTECODE is bypassed by
    # code that sets sys.dont_write_bytecode = False, by python -m compileall / py_compile, and by tools that clear
    # the flag. PYTHONPYCACHEPREFIX sends every bytecode write of every route to a directory outside the artifacts.
    prefix = re.search(r"^ENV PYTHONPYCACHEPREFIX=(/\S+)\s*$", edf_text, re.M)
    srcs = [a if isinstance(a, str) else a.get("source", "") for a in toml.get("artifacts", [])]
    if not prefix:
        fail("environment/Dockerfile must set ENV PYTHONPYCACHEPREFIX=/tmp/pycache (bytecode written despite "
             "PYTHONDONTWRITEBYTECODE, e.g. by compileall or sys.dont_write_bytecode = False, must land outside the "
             "collected artifact; Security hard gate no-opaque-executable, #392762 and #381775)")
    elif any((prefix.group(1).rstrip("/") + "/").startswith(a.rstrip("/") + "/") for a in srcs if a):
        fail(f"environment/Dockerfile: PYTHONPYCACHEPREFIX {prefix.group(1)} lies inside an artifact source")
    numba_dir = re.search(r"^ENV NUMBA_CACHE_DIR=(/\S+)\s*$", edf_text, re.M)
    sources = [a if isinstance(a, str) else a.get("source", "") for a in toml.get("artifacts", [])]
    if not numba_dir:
        fail("environment/Dockerfile must set ENV NUMBA_CACHE_DIR=/tmp/numba_cache (Numba cache=True "
             "writes .nbi/.nbc binaries next to the source, inside the collected artifact)")
    elif any((numba_dir.group(1).rstrip("/") + "/").startswith(s.rstrip("/") + "/") for s in sources if s):
        fail(f"environment/Dockerfile: NUMBA_CACHE_DIR {numba_dir.group(1)} lies inside an artifact source")
    tdf = src / "tests" / "Dockerfile"
    if tdf.is_file() and not re.search(r"pip install[^\n]*pytest==8\.4\.1[^\n]*pytest-json-ctrf==0\.3\.5",
                                       tdf.read_text(encoding="utf-8")):
        fail("tests/Dockerfile must contain RUN pip install pytest==8.4.1 pytest-json-ctrf==0.3.5")
    for literal in ("--ctrf /logs/verifier/ctrf.json", "echo 1 > /logs/verifier/reward.txt",
                    "echo 0 > /logs/verifier/reward.txt"):
        if literal not in test_sh:
            fail(f"tests/test.sh must contain the literal '{literal}'")
    # L2 review of #393540 (2026-11-07, tests - Structure 1, computed score 4.73): "the CTRF files aggregate 27 collected
    # pytest cases into seven records, representing parametrized cases as retries rather than preserving individual
    # case results". pytest-json-ctrf 0.3.5 (required by the script validation) cuts every node id at "["
    # (Report.process_retries), so parametrized cases can never get their own CTRF record. One test class per dataset
    # gives each (dataset, check) its own bracket-free node id (dev/shared/verifier_template/test_state.py, _DatasetChecks).
    if re.search(r"\.parametrize\(|pytest_generate_tests|\.fixture\([^)]*params\s*=", test_code):
        fail("tests/test_state.py uses pytest parametrize: pytest-json-ctrf 0.3.5 merges parametrized cases into one CTRF "
             "record counted as retries (L2 review of #393540). Use one test class per dataset, as _DatasetChecks in "
             "dev/shared/verifier_template/test_state.py")
    # Reference-Object Anti-Cheat, Isolation (#393490 Task Data Validation AR 2026-10-21, FAIL 4.7): "the reward
    # directory is set to 0755, not root-only, both in test.sh and test_state.py ... fails the stated pre-execution
    # reward-directory requirement". Make /logs/verifier root-only (0700) before any submitted code runs and keep it
    # so during pytest; reopen it read-only (0755) only after pytest, once no runner process is left, so Harbor can
    # collect the reward (reference: dev/shared/verifier_template/test.sh and _lock_reward_dir).
    if "subprocess" in test_code and test_sh:
        pre = test_sh.split("pytest ", 1)[0]
        if not re.search(r"chmod 0?700 /logs/verifier", pre):
            fail("tests/test.sh must make /logs/verifier root-only (chmod 0700) before pytest runs submitted code; "
                 "0755 failed Reference-Object Anti-Cheat on #393490 (copy dev/shared/verifier_template/test.sh)")
        lock = re.search(r"def _lock_reward_dir\(\):(.*?)\n\ndef ", test_code, re.S)
        if not lock or "0o700" not in lock.group(1):
            fail("tests/test_state.py _lock_reward_dir must chmod /logs/verifier to 0o700 (root-only) and assert it "
                 "before any submitted code runs (copy dev/shared/verifier_template/test_state.py)")
        # L2 review of #393448 (2026-10-30, Scientific validity FAIL 4.73): "fix reward handling so a protected zero
        # remains available on every verifier failure path". Write reward.txt = 0 as root before pytest, keep it in
        # _lock_reward_dir, rewrite it from an EXIT trap, bound pytest with `timeout`, and write 0 (not nothing) for
        # every pytest status other than 0 (reference: dev/shared/verifier_template/test.sh).
        if "echo 0 > /logs/verifier/reward.txt" not in pre or not re.search(r"trap \S+ EXIT", test_sh) \
                or not re.search(r"timeout\s+(--\S+\s+)*\d+\s+pytest", test_sh) or "no reward written" in test_sh:
            fail("tests/test.sh must keep a protected zero on every verifier failure path (L2 review of #393448): "
                 "echo 0 > /logs/verifier/reward.txt before pytest, an EXIT trap that rewrites it, pytest under "
                 "`timeout` below [verifier].timeout_sec, and reward 0 (never no reward) for any pytest status but 0 "
                 "(copy dev/shared/verifier_template/test.sh)")
        if not lock or 'write_text("0' not in lock.group(1):
            fail("tests/test_state.py _lock_reward_dir must leave the protected zero (reward.txt = 0, written by root) "
                 "after removing planted files (L2 review of #393448; copy dev/shared/verifier_template/test_state.py)")
        # L2 review of #404444 (2026-11-10, tests - Structure 1): "tests/test.sh, lines 49 and 75, deletes reward.txt
        # before rewriting it, creating a narrow interval in which abrupt termination can leave the authoritative reward
        # missing ... Preserve the initialized reward until atomic final replacement". Every reward is published by
        # writing reward.txt.new and renaming it onto reward.txt (mv -f -T / os.replace); reward.txt is never deleted
        # (except a planted directory, before the first publish) and never truncated in place (`echo 1 > reward.txt`
        # truncates first: an empty file is a missing reward too).
        in_place = re.findall(r"echo [01] > /logs/verifier/reward\.txt(?![\w.])", test_sh)
        deletes = [ln for ln in test_sh.splitlines()
                   if re.search(r"\brm\b[^\n#]*/logs/verifier/reward\.txt(?![\w.])", ln)]
        guarded = "[ -d /logs/verifier/reward.txt ]" in test_sh and len(deletes) == 1
        if in_place or (deletes and not guarded) \
                or "mv -f -T /logs/verifier/reward.txt.new /logs/verifier/reward.txt" not in test_sh:
            fail("tests/test.sh must publish every reward by atomic replacement and never delete or truncate reward.txt "
                 "after the protected zero (L2 review of #404444: 'deletes reward.txt before rewriting it ... preserve "
                 "the initialized reward until atomic final replacement'); copy publish_reward from "
                 "dev/shared/verifier_template/test.sh")
        if not lock or "os.replace(" not in lock.group(1) or re.search(r"\btxt\.unlink\(\)", lock.group(1)):
            fail("tests/test_state.py _lock_reward_dir must re-publish the zero by atomic replacement (write "
                 "reward.txt.new, os.replace onto reward.txt) and never unlink reward.txt (L2 review of #404444; copy "
                 "dev/shared/verifier_template/test_state.py)")
    # Pass@1 Reward Validation AR of #390027 (2026-11-11, Test Accuracy FAIL): the CPU watchdog charged CPU time
    # against CPU_LIMIT x wall-clock + 0.5 s; CPU-time accounting is not exact (a virtualised host charged 2.097 CPUs
    # to a load pinned to 2), so a COMPLIANT program was stopped ("a valid CPU-bound two-CPU estimator can receive
    # reward 0 ... a false-negative path"). The limit must be enforced exactly (every runner thread's allowed CPU set
    # against the pinned set) with CPU time only as a backstop with an accounting margin.
    if "class _Limits" in test_code and ("Cpus_allowed_list" not in test_code
                                         or "CPU_ACCOUNTING_MARGIN" not in test_code):
        fail("tests/test_state.py enforces the CPU limit by charging CPU time against wall-clock, which stops compliant "
             "programs on hosts whose CPU accounting runs fast (Pass@1 Reward Validation AR of #390027, Test Accuracy "
             "FAIL: 'a valid CPU-bound two-CPU estimator can receive reward 0'). Port the exact affinity check: "
             "python dev/shared/cpu_watchdog_fix.py tests/test_state.py solution/evidence/isolation_check.py, then "
             "re-run the isolation check (every path PASS, incl. cpu_pinned_long and cpu_thread_widen)")
    # Same review: the judge read solution/evidence/validation.txt, found an isolation path recorded as FAIL and
    # failed the task for it. Shipped evidence must never record a failing probe or check: fix the cause first.
    if ev.is_dir():
        bad = []
        for f in sorted(ev.rglob("*.txt")):
            txt = f.read_text(encoding="utf-8", errors="replace")
            if re.search(r"->\s*FAIL\b|\bSOME FAILED\b|^\s*\[FAIL\]|\bSOME CHECKS FAILED\b", txt, re.M):
                bad.append(f.relative_to(src).as_posix())
        if bad:
            fail(f"shipped evidence records a failed probe or check ({', '.join(bad)}): the auto review reads the "
                 "evidence and fails the task for it (Pass@1 Reward Validation AR of #390027: cpu_pinned recorded as FAIL "
                 "in validation.txt). Fix the cause and re-run; never ship a failing record with an explanation")
    # Task Data Validation AR of #380007 (= folder 381730), 2026-11-14, Security and Malicious Behavior FAIL, Destructive
    # and DoS: "solution/evidence/offline_oracle.py recursively deletes an existing reviewer-supplied artifact output
    # directory before copying results, without restricting it to task-specific or scratch paths". Shipped scripts that a
    # reviewer may run on the host must never delete a path they did not create: shutil.rmtree only on a name bound to
    # tempfile.mkdtemp(...) in the same file, and no `rm -rf` / `rm -r` of a variable or argument in solution/*.sh.
    # (Fixed paths inside a container, e.g. /root/estimator in probe_readonly.py, are not host paths: os.unlink of a
    # literal absolute path is not flagged.)
    sol_dir = src / "solution"
    rm_bad = []
    for f in (sorted(sol_dir.rglob("*.py")) if sol_dir.is_dir() else []):
        code = f.read_text(encoding="utf-8", errors="replace")
        temps = set(re.findall(r"^\s*(\w+)\s*=\s*(?:Path\()?\s*tempfile\.mkdtemp\(", code, re.M))
        for m in re.finditer(r"shutil\.rmtree\(\s*([^,)\s]+)", code):
            if m.group(1) not in temps:
                line = code.count("\n", 0, m.start()) + 1
                rm_bad.append(f"{f.relative_to(src).as_posix()}:{line} shutil.rmtree({m.group(1)})")
    for f in (sorted(sol_dir.rglob("*.sh")) if sol_dir.is_dir() else []):
        for i, line in enumerate(f.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if re.search(r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*\b[^#\n]*\$", line):
                rm_bad.append(f"{f.relative_to(src).as_posix()}:{i} {line.strip()[:60]}")
    if rm_bad:
        fail(f"shipped scripts recursively delete a path they did not create ({'; '.join(rm_bad[:5])}): Security and "
             "Malicious Behavior FAIL on #380007 (Destructive and DoS: offline_oracle.py deleted a reviewer-supplied "
             "output directory). Refuse an existing non-empty target instead (see tasks/task-380007/solution/evidence/"
             "offline_oracle.py), or delete only a tempfile.mkdtemp directory the script created")
    # #404404 v1.0.1 (2026-11-14): evidence logs copied from validation runs carried the host's home-directory paths
    # (C:\Users\<name>\..., /home/<name>/..., /mnt/c/Users/<name>/...), i.e. the author's user name, into the upload.
    # No personal information may ship: write paths relative to the repository (e.g. "<repo>\dev\...").
    # Forward-only (folders, not platform copies): no reviewer has flagged it, so it does not by itself warrant a
    # rework request; every folder is cleaned at its next rebuild.
    home = re.compile(r"[A-Za-z]:[\\/]+Users[\\/]+[^\\/\s]+|/mnt/[a-z]/Users/[^/\s]+|/home/(?!runner\b)[A-Za-z][\w.-]*/")
    leaks = []
    for f in ([] if auditing_copy else sorted(src.rglob("*"))):
        if f.is_file() and f.suffix.lower() in {".txt", ".json", ".md", ".py", ".sh", ".toml", ".csv", ".log"} \
                and f.stat().st_size < 50_000_000:
            m = home.search(f.read_text(encoding="utf-8", errors="replace"))
            if m:
                leaks.append(f"{f.relative_to(src).as_posix()} ({m.group(0)[:40]})")
    if leaks:
        fail(f"files carry a host home-directory path, i.e. a user name ({'; '.join(leaks[:5])}): no personal "
             "information in the upload; replace the prefix with a repository-relative path such as '<repo>\\'")

    # Trainer guidelines v2 ("three words at most"), L2 review of #393448 2026-10-30: "shorten the canonical task name
    # to comply with the naming rule".
    short = name.split("/", 1)[-1]
    if short.count("-") > 2:
        fail(f"task.toml [task].name '{name}' has {short.count('-') + 1} words; the naming rule allows three words at "
             "most (L2 review of #393448); also rename the README title")
    # L2 review of #393448 (Scientific validity): "add scientific references, generation details and a justified
    # expert-time estimate. Supply the second defensible alternative and final-version validation, including
    # repeated hidden-run intermediates and an explicitly recorded offline oracle run" (Data Quality checks 25
    # Positive variants / Deterministic, 28 Reproducibility sweeps; Trainer guidelines: offline oracle run).
    readme = (src / "README.md").read_text(encoding="utf-8") if (src / "README.md").is_file() else ""
    if not re.search(r"(?i)expert time", readme):
        fail("README.md must give a justified expert-time estimate ('Expert time: about N hours' with a breakdown; "
             "L2 review of #393448)")
    if len(re.findall(r"\(\d{4}\)\.", readme)) < 3:
        fail("README.md must cite external scientific references (at least three 'Author (year). Title. Venue' "
             "entries; L2 review of #393448)")
    if not re.search(r"(?i)offline oracle run", readme):
        fail("README.md Verification must record an offline oracle run (agent image, docker run --network none, "
             "solve.sh) and its result (L2 review of #393448)")
    if not re.search(r"(?i)five (repeated )?verifier runs", readme):
        fail("README.md must record five verifier runs on the identical oracle artifact with identical rewards and "
             "intermediate values (Data Quality check 25; L2 review of #393448)")
    if not re.search(r"(?i)second correct alternative|two correct alternatives", readme):
        fail("README.md must report at least two correct alternatives that differ from the oracle and score 1 in the "
             "real verifier (Data Quality check 25 Positive variants; L2 review of #393448)")
    if not re.search(r"(?i)synthetic[- ]data[^\n]{0,60}(plot|comparison)", readme):
        fail("README.md must document a synthetic-data plot and its comparison with the reference (L2 review of #392762, "
             "2026-11-07): text plots in the README plus the reference's estimates against the truth")
    if re.search(r"(?i)correct (alternatives|methods)\s+computed\s+once|(correct\s+(alternatives?|methods?)|comparator)[^.|]{0,200}graded\s+(in\s+the\s+verifier\s+image\s+)?by\s+replay", readme):
        fail("README.md says the correct alternatives were graded by replay of stored outputs: they must run LIVE in the real "
             "verifier, within the per-run limit (L2 review of #393474, 2026-11-07, Correctness 1)")
    # L2 review of #392762 (2026-11-17, Threshold rationale FAIL; the same finding on #404499 2026-11-11): the README
    # reported the correct reference beyond a bound on conforming class-edge data ("reaching 0.020, twice its 0.010
    # allowance"): "the cited calibration does not establish that those bounds cover legitimate variation at these
    # documented inputs". Every bound must cover the whole stated class: the tolerance rule takes the worst error of
    # the correct methods over the hidden-specification fits AND the class-edge fits (tasks/task-404499 README).
    sents = re.split(r"(?<=[.;])\s+", re.sub(r"\s+", " ", readme))
    for k, sent in enumerate(sents):
        if not (re.search(r"(?i)\bedge", " ".join(sents[max(0, k - 3):k + 1]))     # the edge named nearby
                and re.search(r"(?i)\b(reference|correct (method|alternative)s?|alt_\w+|comparator)\b", sent)):
            continue
        over = [x for x in re.findall(r"\b(\d+\.\d+)\s*(?:times|x|of)\s*(?:its |the |every )?(?:`?TOL_\w+`?|bound|tolerance)", sent)
                if float(x) >= 1.0]
        if over or re.search(r"(?i)\bexceeds?\b[^.]{0,40}\b(bound|tolerance)|less precise than the bound|"
                             r"\b(misses|missed|outside) (the|its|a|every) (bound|tolerance)", sent):
            fail(f'README.md reports a correct method beyond a bound at the class edge ("{sent[:150]}"): '
                 "Threshold rationale FAIL (L2 review of #392762, 2026-11-17: the bounds must cover legitimate "
                 "variation at every input the instruction admits). Take the tolerance rule over the hidden "
                 "calibration fits AND the class-edge fits (tasks/task-404499), or state a restriction that removes "
                 "the corner and move the edge specifications to it; re-run the controls at the new bounds")
            break

    if PROBLEMS or not write:
        return
    out = ROOT / "uploads" / f"task-{task_id}.zip"
    out.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(files):
            z.write(p, p.relative_to(src).as_posix())
    names = zipfile.ZipFile(out).namelist()
    print(f"OK: {out.relative_to(ROOT)}  ({len(names)} files, {out.stat().st_size / 1e6:.2f} MB)")
    print("    top level:", sorted({n.split('/')[0] for n in names}))


def stale_zip(task_id):
    """Why uploads/task-<id>.zip differs from tasks/task-<id>/ (None if it matches or does not exist).
    #382876 (L2 review 2026-10-20) was graded on a zip built 2026-10-17, before the duplicate-key fix of
    2026-10-18 reached its verifier: a rule fixed in the folder is not fixed in an old zip."""
    out = ROOT / "uploads" / f"task-{task_id}.zip"
    src = ROOT / "tasks" / f"task-{task_id}"
    if not out.is_file():
        return None
    current = {}
    for dirpath, dirnames, filenames in os.walk(src):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for f in filenames:
            p = Path(dirpath, f)
            current[p.relative_to(src).as_posix()] = p
    with zipfile.ZipFile(out) as z:
        names = set(z.namelist())
        if names != set(current):
            diff = sorted(names ^ set(current))
            return f"file list differs ({len(diff)}: {', '.join(diff[:3])}{' ...' if len(diff) > 3 else ''})"
        changed = sorted(n for n in names if z.read(n) != current[n].read_bytes())
    if changed:
        return f"{len(changed)} file(s) changed since the build ({', '.join(changed[:3])}{' ...' if len(changed) > 3 else ''})"
    return None


# The copy the PLATFORM holds. #393540 was rejected at L2 review 485068 (2026-10-22, score 2) on a zip uploaded
# 2026-10-21 08:12 that passed every rule of that morning; the check-10 rule changed six hours later, --check flagged
# the FOLDER among a dozen refused tasks, and nothing said that a copy under review now failed a known rule. The L2
# review re-runs the QD judges on the uploaded copy, so every rule learned after an upload must be re-applied to it.
SUBMITTED = ROOT / "uploads" / "submitted"


def register_status(task_id):
    """'uploaded' (a platform copy is recorded), 'not-uploaded' (recorded as never sent) or None (unknown: the
    state that let #393474's copy go unaudited for six days). The last register line for the id wins."""
    if (SUBMITTED / f"task-{task_id}.zip").is_file():
        return "uploaded"
    status = None
    reg = SUBMITTED / "register.txt"
    if reg.is_file():
        for line in reg.read_text(encoding="utf-8").splitlines():
            fields = line.split()
            if len(fields) >= 2 and fields[0] == task_id:
                status = "not-uploaded" if fields[1] == "NOT-UPLOADED" else "uploaded"
    return status


def mark_uploaded(task_id, on=None):
    """Record uploads/task-<id>.zip as the copy now on the platform (run right after uploading it). With `on`
    (YYYY-MM-DD) it seeds the register with a copy uploaded that day and never marked: the stale check is
    skipped, because the zip as it is now IS what the platform holds, whatever the folder looks like today."""
    import datetime
    import hashlib
    import shutil
    out = ROOT / "uploads" / f"task-{task_id}.zip"
    if not out.is_file():
        sys.exit(f"{out} does not exist: build it with python tools/make_upload.py {task_id}")
    today = datetime.date.today().isoformat()
    if on is None:
        stale = stale_zip(task_id)
        if stale:
            sys.exit(f"{task_id}: ZIP STALE ({stale}): rebuild before uploading, then mark it")
        note = ""
    else:
        if (SUBMITTED / out.name).is_file():
            sys.exit(f"{task_id}: a platform copy is already recorded ({SUBMITTED.relative_to(ROOT) / out.name}); "
                     "delete it by hand first if it is wrong")
        note = f"  (seeded by hand {today}: the copy uploaded on {on})"
    SUBMITTED.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(out, SUBMITTED / out.name)
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    with open(SUBMITTED / "register.txt", "a", encoding="utf-8") as fh:
        fh.write(f"{task_id}  {on or today}  sha256={digest}{note}\n")
    print(f"{task_id}: platform copy recorded ({SUBMITTED.relative_to(ROOT) / out.name}, sha256 {digest[:12]})")


def mark_not_uploaded(task_id):
    """Record that uploads/task-<id>.zip was never sent to the platform (so --check stops asking)."""
    import datetime
    if (SUBMITTED / f"task-{task_id}.zip").is_file():
        sys.exit(f"{task_id}: a platform copy IS recorded ({SUBMITTED.relative_to(ROOT)}/task-{task_id}.zip); "
                 "remove it by hand only if the platform never received it")
    SUBMITTED.mkdir(parents=True, exist_ok=True)
    with open(SUBMITTED / "register.txt", "a", encoding="utf-8") as fh:
        fh.write(f"{task_id}  NOT-UPLOADED  {datetime.date.today().isoformat()}\n")
    print(f"{task_id}: recorded as not uploaded (mark it with --mark-uploaded {task_id} right after it is)")


def audit_submitted(task_id):
    """Every current rule that the copy on the platform breaks ([] if none or no copy is recorded)."""
    import tempfile
    copy = SUBMITTED / f"task-{task_id}.zip"
    if not copy.is_file():
        return []
    PROBLEMS.clear()
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(copy) as z:
            z.extractall(tmp)
        try:
            main(task_id, write=False, src=tmp)
        except Refused:
            pass
        except Exception as exc:
            PROBLEMS.append(f"checks aborted by {type(exc).__name__}: {exc}")
    found = list(PROBLEMS)
    PROBLEMS.clear()
    return found


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--waive-profile" in args:
        args.remove("--waive-profile")
        WAIVE_PROFILE = True
    if args[:1] == ["--mark-uploaded"] and len(args) in (2, 4) and re.fullmatch(r"\d+", args[1]):
        on = None
        if len(args) == 4:
            if args[2] != "--on" or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", args[3]):
                sys.exit("usage: python tools/make_upload.py --mark-uploaded <id> [--on YYYY-MM-DD]")
            on = args[3]
        mark_uploaded(args[1], on=on)
        sys.exit(0)
    if args[:1] == ["--mark-not-uploaded"] and len(args) == 2 and re.fullmatch(r"\d+", args[1]):
        mark_not_uploaded(args[1])
        sys.exit(0)
    check = args[:1] == ["--check"]
    ids = args[1:] if check else args
    if check and ids == ["all"]:
        ids = sorted(p.name[len("task-"):] for p in (ROOT / "tasks").glob("task-*") if p.is_dir())
    if not ids or (not check and len(ids) != 1) or not all(re.fullmatch(r"\d+", i) for i in ids):
        print(__doc__)
        sys.exit(2)
    refused = 0
    for i in ids:
        PROBLEMS.clear()
        try:
            main(i, write=not check)
        except Refused:
            pass
        except Exception as exc:                       # a check crashed on a broken task: still a refusal
            PROBLEMS.append(f"checks aborted by {type(exc).__name__}: {exc}")
        if PROBLEMS:
            refused += 1
            print(f"{i}: REFUSED ({len(PROBLEMS)} problem(s)):" if check else f"REFUSED ({len(PROBLEMS)} problem(s)):")
            for n, msg in enumerate(PROBLEMS, 1):
                print(f"    {n}. {msg}")
        elif check:
            print(f"{i}: OK (passes every check)")
        if check:
            stale = stale_zip(i)
            if stale:
                print(f"{i}: ZIP STALE: {stale}; never upload it, rebuild with python tools/make_upload.py {i}")
    # A zip whose upload status is unknown cannot be audited as a platform copy: that is how #393474's copy
    # (uploaded 2026-10-21, never marked) reached L2 review 496983 (rejected 2026-10-27) with a sentence --check
    # had refused in the folder for six days. Exit 1 until every zip is marked uploaded or not uploaded.
    unknown = [i for i in ids if (ROOT / "uploads" / f"task-{i}.zip").is_file() and register_status(i) is None] \
        if check else []
    if unknown:
        print("\n" + "-" * 100)
        print("UPLOAD STATUS UNKNOWN: these zips have no register entry, so nothing audits the copy the platform may")
        print("hold. For each: if it was uploaded, run  python tools/make_upload.py --mark-uploaded <id> --on YYYY-MM-DD")
        print("(the zip as it is now is the copy); if it never was, run  --mark-not-uploaded <id>.")
        print("  " + ", ".join(unknown))
        print("-" * 100)
    # Printed last, so it is the first thing read after a long --check all.
    at_risk = {i: audit_submitted(i) for i in ids} if check else {}
    at_risk = {i: p for i, p in at_risk.items() if p}
    if at_risk:
        print("\n" + "=" * 100)
        print("PLATFORM COPY AT RISK: the zip on the platform breaks a rule learned after it was uploaded. An L2 review")
        print("re-runs the judges on that copy (#393540 rejected 2026-10-22). Fix the folder NOW, rebuild, and ask the")
        print("platform for a rework / re-upload before the review; after re-uploading run --mark-uploaded <id>.")
        for i, probs in at_risk.items():
            print(f"{i}: {len(probs)} rule(s) broken by the platform copy:")
            for n, msg in enumerate(probs, 1):
                print(f"    {n}. {msg}")
        print("=" * 100)
    sys.exit(1 if refused or at_risk or unknown else 0)
