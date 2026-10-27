"""Port tests/test_state.py of task 393492 (passed every platform check) to task 394683: same isolation, sandbox,
allowlist and reward-directory code; new contract (three arrival-time quantiles with a relative tolerance)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
src = (ROOT / "tasks/task-393492/tests/test_state.py").read_text(encoding="utf-8")
head_end = src.index("import ctypes")
new_head = '''"""Verifier for intermittent-transport-arrival-time-extrapolation (task 394683).

The submitted program (/root/transit/predict.py) is executed on hidden datasets drawn from the same generative family
as the development datasets (different velocities, switching rates, diffusivities, detector distances, query
distances and particle counts). Its output (t10, t50, t90: the 0.1, 0.5 and 0.9 quantiles of the first arrival time
at the query distance) is compared with the values known by construction (tests/generate_data.py: the quantiles are
computed exactly from the generating parameters through the Laplace transform of the first-passage law; nothing is
estimated from the simulated arrivals). Each quantile must be within the relative error TOL_REL of the truth
(|estimate / truth - 1| <= TOL_REL), as stated in the instruction. The task passes only if every hidden dataset
passes every check.
Grading is offline: every launched program gets a seccomp filter under which every non-local socket
and io_uring fail with a permission error (_disable_network); a probe under the same filter must
find exactly that and reach nothing (test_graded_offline, exit status 0 only).
Only the standard library, numpy, scipy, pandas and numba can be imported (ALLOWLIST_GUARD,
test_package_allowlist). A run counts only if the program exits with status 0 (see _run);
nothing it leaves behind (files anywhere, IPC objects, processes) survives into the next run
(see _purge_runner_state).
"""
'''
src = new_head + src[head_end:]
rep = [
    ('ESTIMATOR_DIR = Path("/root/recovery")\nENTRY = "recover.py"\nDATA_ROOT = Path(os.environ.get("CODE_DATA_ROOT", "/tests/data"))',
     'ESTIMATOR_DIR = Path("/root/transit")\nENTRY = "predict.py"\nDATA_ROOT = Path(os.environ.get("TRANSIT_DATA_ROOT", "/tests/data"))'),
    ('CALL_TIMEOUT_SEC = 1800\nKEYS = ("code_length", "dual_basis")\nN_MIN, N_MAX = 96, 191            # code length range stated in the instruction\n',
     'CALL_TIMEOUT_SEC = 1800\nKEYS = ("t10", "t50", "t90")\nTOL_REL = 0.03                   # relative error bound on each quantile, stated in the instruction\n'),
    ("/root/recovery", "/root/transit"), ("recover.py", "predict.py"),
    ('        # the hidden intercept is stored as hidden_bits.txt and handed over under the documented name\n        for name in ("bits.txt",):',
     '        # the hidden files are stored as hidden_<name> and handed over under the documented names\n        for name in ("arrivals.csv", "query.json"):'),
    ('prefix="code_"', 'prefix="transit_"'), ('prefix="codedata_"', 'prefix="transitdata_"'),
    ('            # numbers are kept exact (decimal.Decimal) so _contract sees the value as written: 104.0 or\n            # 1.04e2 is a decimal literal, not the integer the instruction requires',
     '            # numbers are kept exact (decimal.Decimal) so _contract sees the value as written (-0.0, 1e-400\n            # and other literals that binary floats would hide; see _contract)'),
    ('on one hidden intercept as the unprivileged runner', 'on one hidden dataset as the unprivileged runner'),
    ('{"code_length": ..., "code_length": ..., "dual_basis": ...} would look like an object with exactly\n    the required keys.',
     '{"t10": ..., "t10": ..., "t50": ..., "t90": ...} would look like an object with exactly the required\n    keys.'),
]
for a, b in rep:
    assert a in src, a[:60]
    src = src.replace(a, b)
tail_start = src.index("def _rank(rows):")
new_tail = '''def _contract(results, ds):
    """The complete output contract, checked in this order before any value is used: an output was produced; it
    is a JSON object with exactly the keys t10, t50, t90 (each once); every value is a JSON number (not a boolean,
    not a string, not null), finite, strictly positive on the exact written literal (decimal.Decimal: -0.0, 1e-400
    and similar are rejected), and the three values are strictly increasing (t10 < t50 < t90). Returns the three
    values as floats only if every check holds.
    Every test that grades the result calls this first, so no comparison ever runs on a non-conforming artifact."""
    res, log = results[ds]
    assert res is not None, f"{ds}: program produced no usable output: {log}"
    assert isinstance(res, dict), f"{ds}: top-level JSON must be an object"
    expected = set(KEYS)
    assert set(res) == expected, (f"{ds}: keys must be exactly {sorted(expected)}; "
                                  f"missing {sorted(expected - set(res))}, extra {sorted(set(res) - expected)}")
    vals = []
    for key in KEYS:
        x = res[key]
        assert isinstance(x, (int, decimal.Decimal)) and not isinstance(x, bool), \\
            f"{ds}: {key} must be a JSON number (got {type(x).__name__})"
        x = decimal.Decimal(x)
        assert x.is_finite(), f"{ds}: {key} must be finite"
        assert x > 0, f"{ds}: {key} must be strictly positive (got {x})"
        vals.append(float(x))
        assert math.isfinite(vals[-1]) and vals[-1] > 0, f"{ds}: {key} = {x} is not representable as a positive float"
    assert vals[0] < vals[1] < vals[2], f"{ds}: the quantiles must increase strictly: t10 < t50 < t90, got {vals}"
    return vals


def test_graded_offline(offline):
    """The program runs without network access, as the instruction requires, and the stated sandbox
    rules hold: during grading, creating any socket other than a local AF_UNIX or AF_NETLINK socket
    fails with a permission error, and so does io_uring. Every program the verifier launches gets the
    seccomp filter (_disable_network); NET_PROBE, launched exactly like the program (as the runner,
    under the filter), must find every IPv4, IPv6 and packet socket refused with a permission error,
    a local AF_UNIX socket still usable, io_uring_setup refused with a permission error, and no public
    endpoint reachable (exit status 0). A socket that can be created, even if nothing answers, fails."""
    meaning = {1: "a non-local socket could be created (no permission error)", 2: "a public endpoint was reached",
               3: "AF_UNIX refused or io_uring not refused with a permission error"}
    assert offline == 0, (f"grading sandbox does not match the instruction: probe exit status {offline} "
                          f"({meaning.get(offline, 'probe failed')})")


def test_package_allowlist(offline, allowlist):
    """The program may use only Python 3.11's standard library and numpy, scipy, pandas and numba,
    as the instruction states. Every program the verifier launches runs under ALLOWLIST_GUARD; a probe
    launched exactly like the program must be able to use the four packages (including a cached Numba
    compilation) and must get ModuleNotFoundError for every other package installed in the verifier
    image (pytest, pluggy, packaging, pip, setuptools, ...) and for the packages' own dependencies
    imported directly."""
    status, err = allowlist
    assert status == 0, f"package allowlist not enforced as stated (probe exit status {status}):\\n{err}"


def test_program_present():
    """The deliverable /root/transit/predict.py exists."""
    assert (ESTIMATOR_DIR / ENTRY).is_file(), f"missing {ESTIMATOR_DIR / ENTRY}"


@pytest.mark.parametrize("ds", DATASETS)
def test_output_contract(results, ds):
    """Output JSON is an object with exactly the keys t10, t50, t90, each a finite, strictly positive JSON number
    (booleans, strings, null, -0.0 and non-finite literals rejected on the exact written value), strictly increasing
    (see _contract)."""
    _contract(results, ds)


@pytest.mark.parametrize("ds", DATASETS)
@pytest.mark.parametrize("key", KEYS)
def test_quantile(results, ds, key):
    """The output first passes the complete contract (_contract); then the quantile `key` (t10, t50 or t90: the
    0.1, 0.5 or 0.9 quantile of the first arrival time at the query distance) is within the relative error TOL_REL of
    the exact value computed from the generating parameters: |estimate / truth - 1| <= TOL_REL, as the instruction
    states."""
    vals = dict(zip(KEYS, _contract(results, ds)))
    truth = float(TRUTH[ds][key])
    err = vals[key] / truth - 1.0
    print(f"RESULT {ds} {key} {vals[key]:.6f} {truth:.6f} {err:+.5f}")   # for the record (pytest -rA); no effect
    assert abs(err) <= TOL_REL, (f"{ds}: {key} = {vals[key]:.5f}, truth {truth:.5f}: relative error {err:+.4f} "
                                 f"exceeds {TOL_REL}")
'''
src = src[:tail_start] + new_tail
out = ROOT / "tasks/task-394683/tests/test_state.py"
out.write_text(src, encoding="utf-8", newline="\n")
print("written", len(src.splitlines()), "lines")
for bad in ("recovery", "recover", "intercept", "bits", "code_length", "dual"):
    for i, line in enumerate(src.splitlines(), 1):
        if bad in line:
            print("LEFTOVER", bad, i, line.strip()[:100])
