"""Build tasks/task-381774/tests/{test_state.py,test.sh,Dockerfile} and environment/Dockerfile from #394683's
verifier (which passes make_upload --check), with #393534's data contract and the #381774 wording."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "tasks" / "task-394683"
DST = ROOT / "tasks" / "task-381774"


def rep(s, old, new, count=None):
    n = s.count(old)
    assert n, f"not found: {old[:70]!r}"
    if count is not None:
        assert n == count, f"{old[:60]!r}: {n} occurrences, expected {count}"
    return s.replace(old, new)


s = (SRC / "tests" / "test_state.py").read_text(encoding="utf-8")
s = rep(s, '"""Verifier for split-order-reflexivity.', '"""Verifier for unrecorded-caller-cascades.')
s = rep(s, "  * branching matrix: every entry within TOL_A (absolute)",
        "  * response matrix among the three recorded species: every entry within TOL_A (absolute)")
s = rep(s, "  * endogenous fraction of every instrument: within TOL_F (absolute)",
        "  * response fraction of every recorded species: within TOL_F (absolute)")
a = s.index("Tolerance rule (README.md, Verification)")
b = s.index("Grading is offline:")
s = s[:a] + (
    "Tolerance rule (README.md, Verification): each tolerance is the smallest multiple of 0.005 that is at\n"
    "least 1.25 x the worst absolute error of the correct methods over all calibration fits\n"
    "(solution/evidence/calibration_table.txt):\n"
    "A 1.25 x @EA@ = @RA@ -> @TA@; spectral radius 1.25 x @ER@ = @RR@ -> @TR@;\n"
    "response fraction 1.25 x @EF@ = @RF@ -> @TF@.\n") + s[b:]
s = rep(s, 'DATA_ROOT = Path(os.environ.get("TRADE_DATA_ROOT", "/tests/data"))',
        'DATA_ROOT = Path(os.environ.get("CALL_DATA_ROOT", "/tests/data"))')
s = rep(s, "CALL_TIMEOUT_SEC = 900", "CALL_TIMEOUT_SEC = 600")
s = re.sub(r"TOL_A = [0-9.]+\nTOL_RHO = [0-9.]+\nTOL_F = [0-9.]+\n",
           "# Tolerances (the only place they are set; rule and arithmetic in the module docstring)\n"
           "TOL_A = 0.035\nTOL_RHO = 0.030\nTOL_F = 0.045\n", s)
s = rep(s, '{"branching_matrix": ..., "branching_matrix": ..., "endogenous_fraction": ...}',
        '{"response_matrix": ..., "response_matrix": ..., "response_fraction": ...}')
s = rep(s, 'work = Path(tempfile.mkdtemp(prefix="trade_"))         #',
        'work = Path(tempfile.mkdtemp(prefix="calls_"))         #')
s = rep(s, 'data = Path(tempfile.mkdtemp(prefix="tradedata_"))     #',
        'data = Path(tempfile.mkdtemp(prefix="callsdata_"))     #')
s = rep(s, 'for name in ("trades.csv", "record.csv"):', 'for name in ("calls.csv", "record.csv"):')
s = s.replace("branching ratios are non-negative", "response ratios are non-negative")
s = s.replace("branching ratios non-negative", "response ratios non-negative")
s = s.replace("branching_matrix", "response_matrix").replace("endogenous_fraction", "response_fraction")
a = s.index("def test_response_matrix(results, ds):")
b = s.index("    A, _ = _contract(results, ds)", a)
s = s[:a] + ('def test_response_matrix(results, ds):\n'
             '    """The output first passes the complete contract (_contract); then every entry of the response matrix is within TOL_A of the true expected number of\n'
             '    calls of recorded species i directly evoked by one call of recorded species j."""\n') + s[b:]
s = rep(s, "submitted branching matrix is within TOL_RHO", "submitted response matrix is within TOL_RHO")
a = s.index("def test_response_fraction(results, ds):")
b = s.index("    _, f = _contract(results, ds)", a)
s = s[:a] + ('def test_response_fraction(results, ds):\n'
             '    """The output first passes the complete contract (_contract); then every species\' response fraction is within TOL_F of the realised share of\n'
             '    its recorded calls that were evoked by an earlier call, recorded or not."""\n') + s[b:]
for bad in ("trade", "instrument", "branching", "endogenous", "TRADE", "plan", "decision"):
    hits = [ln for ln in s.splitlines() if bad in ln]
    if hits:
        print(f"remaining {bad!r}:", *hits[:6], sep="\n    ")
(DST / "tests").mkdir(parents=True, exist_ok=True)
(DST / "tests" / "test_state.py").write_text(s, encoding="utf-8", newline="\n")

t = (SRC / "tests" / "test.sh").read_text(encoding="utf-8")
t = rep(t, "six runs of at most 900 s each\n# = 5820 s", "six runs of at most 600 s each\n# = 4020 s")
t = rep(t, "The bound is 6600 s, and\n# [verifier].timeout_sec = 7200 lies above it.",
        "The bound is 4800 s, and\n# [verifier].timeout_sec = 5400 lies above it.")
t = rep(t, "beyond the 900 s of each run.", "beyond the 600 s of each run.")
t = rep(t, "timeout --kill-after=20 6600 pytest", "timeout --kill-after=20 4800 pytest")
(DST / "tests" / "test.sh").write_text(t, encoding="utf-8", newline="\n")

(DST / "tests" / "Dockerfile").write_text((SRC / "tests" / "Dockerfile").read_text(encoding="utf-8"),
                                          encoding="utf-8", newline="\n")
(DST / "environment").mkdir(exist_ok=True)
(DST / "environment" / "Dockerfile").write_text(
    (SRC / "environment" / "Dockerfile").read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
print("written")
