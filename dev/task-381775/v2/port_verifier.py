"""Port dev/shared/verifier_template/test_state.py (and test.sh, isolate_packages.py, Dockerfile) to #381775.
Only task-specific parts change: names and docstrings of the output contract (cascade_matrix, caused_fraction), the
data file names (events.csv, epochs.csv), CALL_TIMEOUT_SEC = 1200, the tolerance block (written later by
apply_tol.py), and run_times.json (per-dataset seconds, as in tasks/task-394683). Re-run after a template change.
usage: python port_verifier.py"""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TPL = ROOT / "dev" / "shared" / "verifier_template"
TESTS = ROOT / "tasks" / "task-381775" / "tests"
s = (TPL / "test_state.py").read_text(encoding="utf-8")


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (old[:70], s.count(old))
    s = s.replace(old, new)


head_end = s.index('Grading is offline:')
s = '''"""Verifier for remediation-audit-cascades.

The submitted estimator (/root/estimator/estimate.py) is executed on hidden datasets that are
drawn from the same generative family as the development datasets but with different
parameters. Its estimates are compared with the ground truth known by construction
(tests/generate_data.py, seeded simulation in the cluster representation; nothing is fitted):
  * cascade matrix: every entry within TOL_A (absolute)
  * spectral radius of the submitted matrix (recomputed here): within TOL_RHO (absolute)
  * caused fraction of every type: within TOL_F (absolute)
The task passes only if every hidden dataset passes every check.
@TOLRULE@
''' + s[head_end:]
rep("CALL_TIMEOUT_SEC = 600\n", "CALL_TIMEOUT_SEC = 1200\n")
rep('''    {"response_matrix": ..., "response_matrix": ..., "response_fraction": ...} would look like an object with exactly the required keys."""''',
    '''    {"cascade_matrix": ..., "cascade_matrix": ..., "caused_fraction": ...} would look like an object with exactly the
    required keys."""''')
rep('        for name in ("calls.csv", "record.csv"):', '        for name in ("events.csv", "epochs.csv"):')
s = s.replace("response_matrix", "cascade_matrix").replace("response_fraction", "caused_fraction")
rep('''    produced; it is a JSON object with exactly the keys cascade_matrix and caused_fraction;
    cascade_matrix is a list of 3 lists of 3 JSON numbers and caused_fraction a list of 3 JSON
    numbers (integers or decimal literals, never strings or booleans, checked before any conversion);
    every value is finite; response ratios are non-negative''', '''    produced; it is a JSON object with exactly the keys cascade_matrix and caused_fraction;
    cascade_matrix is a list of 3 lists of 3 JSON numbers and caused_fraction a list of 3 JSON
    numbers (integers or decimal literals, never strings or booleans, checked before any conversion);
    every value is finite; matrix entries are non-negative''')
rep("values finite, response ratios non-negative, fractions in [0, 1] (see _contract).",
    "values finite, matrix entries non-negative, fractions in [0, 1] (see _contract).")
rep('''        """The output first passes the complete contract (_contract); then every entry of the response matrix is within TOL_A of the true expected number of
        species-i calls directly evoked by one species-j call."""''',
    '''        """The output first passes the complete contract (_contract); then every entry of the cascade
        matrix is within TOL_A of the true A[i][j], the mean number of type-i children of one type-j event."""''')
rep('''        """The output first passes the complete contract (_contract); then the spectral radius recomputed from the submitted response matrix is within TOL_RHO
        of the true spectral radius."""''',
    '''        """The output first passes the complete contract (_contract); then the spectral radius recomputed
        from the submitted cascade matrix is within TOL_RHO of the true spectral radius."""''')
rep('''        """The output first passes the complete contract (_contract); then every species' response fraction is within TOL_F of the realised share of
        its recorded calls that were evoked by an earlier call."""''',
    '''        """The output first passes the complete contract (_contract); then every type's caused fraction is
        within TOL_F of the realised share of its rows in events.csv that have a parent event."""''')
# per-dataset run times (diagnostics only, kept out of diagnostics.json)
rep('''    _expose_estimator()
    try:
        res = {ds: _run(ds) for ds in DATASETS}
    finally:
        _kill_runner_processes()
        _purge_runner_state()
    _write_diagnostics(res)
    return res''', '''    _expose_estimator()
    res, times = {}, {}
    try:
        for ds in DATASETS:
            t = time.monotonic()
            res[ds] = _run(ds)
            times[ds] = round(time.monotonic() - t, 1)
    finally:
        _kill_runner_processes()
        _purge_runner_state()
    _write_diagnostics(res)
    _write_run_times(times)
    return res''')
rep('''def _diagnostics_file(results):''', '''def _write_run_times(times):
    """Diagnostics only (never read by Harbor): the wall-clock seconds of each dataset's run, from the start of
    its setup to the end of its cleanup (an upper bound on the program's own time, which _run limits to
    CALL_TIMEOUT_SEC), in /logs/verifier/run_times.json. Kept apart from diagnostics.json, which holds only
    values that repeated runs on the same artifact must reproduce exactly."""
    if not AS_ROOT:
        return
    try:
        Path("/logs/verifier/run_times.json").write_text(json.dumps(
            {"limit_sec": CALL_TIMEOUT_SEC, "seconds": times}, indent=1, sort_keys=True))
    except Exception as exc:                               # never affects the verdict
        print(f"run times not written: {exc!r}")


def _diagnostics_file(results):''')
for bad in ("species", "calls.csv", "vocal", "response"):
    assert bad not in s, bad
# tolerance block: keep the current one of the task until apply_tol.py writes the calibrated one
old = (TESTS / "test_state.py").read_text(encoding="utf-8")
import re
tol_old = re.search(r"\nTOL_A = [\d.]+\nTOL_RHO = [\d.]+\nTOL_F = [\d.]+\n", old).group(0)
s = re.sub(r"\nTOL_A = [\d.]+\nTOL_RHO = [\d.]+\nTOL_F = [\d.]+\n", tol_old, s)
s = s.replace("@TOLRULE@", "Tolerance rule (README.md, Verification): @TOLRULE_PENDING@")
(TESTS / "test_state.py").write_text(s, encoding="utf-8", newline="\n")
for f in ("isolate_packages.py", "Dockerfile"):
    shutil.copyfile(TPL / f, TESTS / f)
# test.sh: the session bound for runs of 1200 s (the template counts runs of 600 s)
sh = (TPL / "test.sh").read_text(encoding="utf-8")
for a, b in (("""network probe (at most 120 s) + the package and limits probes (at most 300 s each) + six runs of at most
# 600 s each = 4320 s, plus cleanup between runs (a few seconds per run). The bound is 4800 s, and
# [verifier].timeout_sec = 5400 lies above it. The instruction states that no limit applies to the
# combined time of the runs beyond the 600 s of each run.""",
             """network probe (at most 120 s) + the package and limits probes (at most 300 s each) + six runs of at most
# 1200 s each = 7920 s, plus cleanup between runs (a few seconds per run). The bound is 8400 s, and
# [verifier].timeout_sec = 9000 lies above it. The instruction states that no limit applies to the
# combined time of the runs beyond the 1200 s of each run."""),
             ("timeout --kill-after=20 4800 pytest", "timeout --kill-after=20 8400 pytest")):
    assert sh.count(a) == 1, a[:50]
    sh = sh.replace(a, b)
(TESTS / "test.sh").write_text(sh, encoding="utf-8", newline="\n")
print("ported; TOL block:", tol_old.strip().replace("\n", " "))
