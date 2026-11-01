"""One-off: adapt #381774's test_state.py (copied into tasks/task-404460/tests/) to this task's contract."""
from pathlib import Path

p = Path(__file__).resolve().parents[3] / "tasks" / "task-404460" / "tests" / "test_state.py"
s = p.read_text(encoding="utf-8")


def rep(a, b, cnt=1):
    global s
    assert s.count(a) == cnt, (a, s.count(a))
    s = s.replace(a, b)


rep('"""Verifier for unrecorded-caller-cascades.', '"""Verifier for hot-potato-reflexivity.')
rep("""  * response matrix among the three recorded species: every entry within TOL_A (absolute)
  * spectral radius of the submitted matrix (recomputed here): within TOL_RHO (absolute)
  * response fraction of every recorded species: within TOL_F (absolute)""",
    """  * decision matrix among the three instruments: every entry within TOL_B (absolute)
  * reflexivity index (growth factor per generation of a cascade): within TOL_R (absolute)
  * endogenous fraction of every instrument: within TOL_F (absolute)""")
rep("""A 1.25 x 0.0238 = 0.02975 -> 0.030; spectral radius 1.25 x 0.0141 = 0.017625 -> 0.020;
response fraction 1.25 x 0.0373 = 0.046625 -> 0.050.""", "@TOLRULE@")
rep('os.environ.get("CALL_DATA_ROOT"', 'os.environ.get("TRADE_DATA_ROOT"')
rep("""TOL_A = 0.030
TOL_RHO = 0.020
TOL_F = 0.050""", """TOL_B = @TOLB@
TOL_R = @TOLR@
TOL_F = @TOLF@""")
rep("""{"response_matrix": ..., "response_matrix": ..., "response_fraction": ...} would look like an object with exactly the required keys.""",
    """{"decision_matrix": ..., "decision_matrix": ..., "reflexivity_index": ..., "endogenous_fraction": ...} would look like
    an object with exactly the required keys.""")
rep('prefix="calls_"', 'prefix="trades_"')
rep('prefix="callsdata_"', 'prefix="tradesdata_"')
rep('for name in ("calls.csv", "record.csv"):', 'for name in ("trades.csv", "record.csv"):')
rep("""            A, f = _contract(results, ds)
        except AssertionError as exc:
            rec["contract"] = str(exc)
        else:
            rho = float(np.max(np.abs(np.linalg.eigvals(A))))
            rec["contract"] = "ok"
            rec["abs_error"] = {
                "response_matrix_max": float(np.abs(A - np.asarray(TRUTH[ds]["response_matrix"])).max()),
                "spectral_radius": abs(rho - TRUTH[ds]["spectral_radius"]),
                "response_fraction_max": float(np.abs(f - np.asarray(TRUTH[ds]["response_fraction"])).max())}""",
    """            Bm, R, f = _contract(results, ds)
        except AssertionError as exc:
            rec["contract"] = str(exc)
        else:
            rec["contract"] = "ok"
            rec["abs_error"] = {
                "decision_matrix_max": float(np.abs(Bm - np.asarray(TRUTH[ds]["decision_matrix"])).max()),
                "reflexivity_index": abs(R - TRUTH[ds]["reflexivity_index"]),
                "endogenous_fraction_max": float(np.abs(f - np.asarray(TRUTH[ds]["endogenous_fraction"])).max())}""")

CONTRACT = '''def _contract(results, ds):
    """The complete output contract, checked in this order before any value is used: an output was
    produced; it is a JSON object with exactly the keys decision_matrix, reflexivity_index and
    endogenous_fraction; decision_matrix is a list of 3 lists of 3 JSON numbers, reflexivity_index one
    JSON number and endogenous_fraction a list of 3 JSON numbers (integers or decimal literals, never
    strings or booleans, checked before any conversion); every value is finite; matrix entries and the
    reflexivity index are non-negative and fractions lie in [0, 1], all checked on the exact written
    value (so -1e-324, which a float would round to -0.0, is negative). Returns (B, R, f) only if every
    check holds. Every test that grades accuracy calls this first, so no correctness comparison ever
    runs on a non-conforming artifact."""
    res, log = results[ds]
    assert res is not None, f"{ds}: estimator produced no usable output: {log}"
    assert isinstance(res, dict), f"{ds}: top-level JSON must be an object"
    expected = {"decision_matrix", "reflexivity_index", "endogenous_fraction"}
    assert set(res) == expected, (f"{ds}: keys must be exactly {sorted(expected)}; "
                                  f"missing {sorted(expected - set(res))}, extra {sorted(set(res) - expected)}")
    bm, ri, ef = res["decision_matrix"], res["reflexivity_index"], res["endogenous_fraction"]
    assert isinstance(bm, list) and len(bm) == D and all(isinstance(r, list) and len(r) == D for r in bm), \\
        f"{ds}: decision_matrix must be a list of {D} lists of {D} numbers"
    assert all(_is_number(x) for r in bm for x in r), f"{ds}: decision_matrix entries must be JSON numbers"
    assert _is_number(ri), f"{ds}: reflexivity_index must be a JSON number"
    assert isinstance(ef, list) and len(ef) == D, f"{ds}: endogenous_fraction must be a list of {D} numbers"
    assert all(_is_number(x) for x in ef), f"{ds}: endogenous_fraction entries must be JSON numbers"
    assert all(_finite(x) for r in bm for x in r), f"{ds}: decision_matrix has non-finite entries"
    assert _finite(ri), f"{ds}: reflexivity_index is not finite"
    assert all(_finite(x) for x in ef), f"{ds}: endogenous_fraction has non-finite entries"
    # range checks on the exact written values (before any rounding to binary floats)
    assert all(x >= 0 for r in bm for x in r), f"{ds}: decision_matrix has negative entries"
    assert ri >= 0, f"{ds}: reflexivity_index is negative"
    assert all(0 <= x <= 1 for x in ef), f"{ds}: endogenous_fraction outside [0, 1]"
    return np.asarray([[float(x) for x in r] for r in bm]), float(ri), np.asarray([float(x) for x in ef])


'''
i0 = s.index("def _contract(results, ds):")
i1 = s.index("def test_graded_offline(offline):")
s = s[:i0] + CONTRACT + s[i1:]

TESTS = '''@pytest.mark.parametrize("ds", DATASETS)
def test_output_contract(results, ds):
    """Output JSON is an object with exactly the keys decision_matrix (a list of 3 lists of 3 JSON
    numbers), reflexivity_index (a JSON number) and endogenous_fraction (a list of 3 JSON numbers);
    strings and booleans are rejected; values finite, matrix entries and the index non-negative,
    fractions in [0, 1] (see _contract)."""
    _contract(results, ds)


@pytest.mark.parametrize("ds", DATASETS)
def test_decision_matrix(results, ds):
    """The output first passes the complete contract (_contract); then every entry of the decision
    matrix is within TOL_B of the true expected number of instrument-i decisions evoked by one
    instrument-j trade."""
    Bm, _, _ = _contract(results, ds)
    truth = np.asarray(TRUTH[ds]["decision_matrix"])
    err = np.abs(Bm - truth)
    i, j = np.unravel_index(np.argmax(err), err.shape)
    assert err.max() <= TOL_B, (f"{ds}: decision_matrix[{i}][{j}] = {Bm[i, j]:.4f}, "
                                f"abs error {err.max():.4f} > {TOL_B}")


@pytest.mark.parametrize("ds", DATASETS)
def test_reflexivity_index(results, ds):
    """The output first passes the complete contract (_contract); then the reflexivity index is within
    TOL_R of the true growth factor per generation of a cascade (the spectral radius of the
    next-generation mean matrix over instrument and burst status, computed from the generating
    parameters in tests/generate_data.py)."""
    _, R, _ = _contract(results, ds)
    true_r = TRUTH[ds]["reflexivity_index"]
    assert abs(R - true_r) <= TOL_R, (f"{ds}: reflexivity_index {R:.4f}, "
                                      f"abs error {abs(R - true_r):.4f} > {TOL_R}")


@pytest.mark.parametrize("ds", DATASETS)
def test_endogenous_fraction(results, ds):
    """The output first passes the complete contract (_contract); then every instrument's endogenous
    fraction is within TOL_F of the realised share of its recorded trades that belong to evoked
    decisions."""
    _, _, f = _contract(results, ds)
    truth = np.asarray(TRUTH[ds]["endogenous_fraction"])
    err = np.abs(f - truth)
    i = int(np.argmax(err))
    assert err.max() <= TOL_F, (f"{ds}: endogenous_fraction[{i}] = {f[i]:.4f}, "
                                f"abs error {err.max():.4f} > {TOL_F}")
'''
i0 = s.index('@pytest.mark.parametrize("ds", DATASETS)\ndef test_output_contract')
s = s[:i0] + TESTS
p.write_text(s, encoding="utf-8", newline="\n")
print("ok")
