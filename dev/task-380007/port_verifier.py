"""One-off: adapt the copied verifier template (tests/test_state.py) to informed-trade-reflexivity's contract."""
import sys
from pathlib import Path

p = Path(sys.argv[1])
s = p.read_text(encoding="utf-8")


def rep(old, new):
    global s
    assert s.count(old) == 1, (old[:70], s.count(old))
    s = s.replace(old, new)


head_old = s[:s.index("Grading is offline:")]
head_new = '''"""Verifier for informed-trade-reflexivity.

The submitted estimator (/root/estimator/estimate.py) is executed on hidden datasets that are
drawn from the same generative family as the development datasets but with different
parameters. Its estimates are compared with the ground truth known by construction
(tests/generate_data.py, seeded simulation; nothing is fitted):
  * response matrix A_X (endogenous trades per exogenous parent trade): every entry within TOL_A (absolute)
  * damping factor kappa: within TOL_K (absolute)
  * spectral radius of the feedback matrix kappa A_X, recomputed here from the submitted values: within
    TOL_RHO (absolute)
  * endogenous fraction of every instrument: within TOL_F (absolute)
The reward is 1 only if every hidden dataset passes every check.
Tolerance rule (README.md, Verification): PROVISIONAL values, set before calibration; replaced by the
calibration rule and its arithmetic (solution/evidence/calibration_table.txt) before upload.
'''
s = s.replace(head_old, head_new)
rep('''TOL_A = 0.035
TOL_RHO = 0.030
TOL_F = 0.040''', '''TOL_A = 0.060          # PROVISIONAL (before calibration)
TOL_K = 0.060          # PROVISIONAL
TOL_RHO = 0.040        # PROVISIONAL
TOL_F = 0.040          # PROVISIONAL''')
rep('''    {"response_matrix": ..., "response_matrix": ..., "response_fraction": ...} would look like an object with exactly the required keys."""''',
    '''    {"response_matrix": ..., "response_matrix": ..., "damping": ..., "endogenous_fraction": ...} would look like an
    object with exactly the required keys."""''')
rep('for name in ("calls.csv", "record.csv"):', 'for name in ("trades.csv", "record.csv"):')
rep('''            A, f = _contract(results, ds)
        except AssertionError as exc:
            rec["contract"] = str(exc)
        else:
            rho = float(np.max(np.abs(np.linalg.eigvals(A))))
            rec["contract"] = "ok"
            rec["abs_error"] = {
                "response_matrix_max": float(np.abs(A - np.asarray(TRUTH[ds]["response_matrix"])).max()),
                "spectral_radius": abs(rho - TRUTH[ds]["spectral_radius"]),
                "response_fraction_max": float(np.abs(f - np.asarray(TRUTH[ds]["response_fraction"])).max())}''',
    '''            A, k, f = _contract(results, ds)
        except AssertionError as exc:
            rec["contract"] = str(exc)
        else:
            rho = float(np.max(np.abs(np.linalg.eigvals(k * A))))
            rec["contract"] = "ok"
            rec["abs_error"] = {
                "response_matrix_max": float(np.abs(A - np.asarray(TRUTH[ds]["response_matrix"])).max()),
                "damping": abs(k - TRUTH[ds]["damping"]),
                "feedback_radius": abs(rho - TRUTH[ds]["feedback_radius"]),
                "endogenous_fraction_max": float(np.abs(f - np.asarray(TRUTH[ds]["endogenous_fraction"])).max())}''')

c0 = s.index("def _contract(results, ds):")
c1 = s.index("def test_graded_offline(offline):")
s = s[:c0] + '''def _contract(results, ds):
    """The complete output contract, checked in this order before any value is used: an output was
    produced; it is a JSON object with exactly the keys response_matrix, damping and endogenous_fraction;
    response_matrix is a list of 3 lists of 3 JSON numbers, damping one JSON number and endogenous_fraction
    a list of 3 JSON numbers (integers or decimal literals, never strings or booleans, checked before any
    conversion); every value is finite; matrix entries are non-negative and the damping and the fractions
    lie in [0, 1], all checked on the exact written value (so -1e-324, which a float would round to -0.0,
    is negative). Returns (A, kappa, f) only if every check holds. Every test that grades accuracy calls
    this first, so no correctness comparison ever runs on a non-conforming artifact."""
    res, log = results[ds]
    assert res is not None, f"{ds}: estimator produced no usable output: {log}"
    assert isinstance(res, dict), f"{ds}: top-level JSON must be an object"
    expected = {"response_matrix", "damping", "endogenous_fraction"}
    assert set(res) == expected, (f"{ds}: keys must be exactly {sorted(expected)}; "
                                  f"missing {sorted(expected - set(res))}, extra {sorted(set(res) - expected)}")
    bm, kd, ef = res["response_matrix"], res["damping"], res["endogenous_fraction"]
    assert isinstance(bm, list) and len(bm) == D and all(isinstance(r, list) and len(r) == D for r in bm), \\
        f"{ds}: response_matrix must be a list of {D} lists of {D} numbers"
    assert all(_is_number(x) for r in bm for x in r), f"{ds}: response_matrix entries must be JSON numbers"
    assert _is_number(kd), f"{ds}: damping must be a JSON number"
    assert isinstance(ef, list) and len(ef) == D, f"{ds}: endogenous_fraction must be a list of {D} numbers"
    assert all(_is_number(x) for x in ef), f"{ds}: endogenous_fraction entries must be JSON numbers"
    assert all(_finite(x) for r in bm for x in r), f"{ds}: response_matrix has non-finite entries"
    assert _finite(kd), f"{ds}: damping is not finite"
    assert all(_finite(x) for x in ef), f"{ds}: endogenous_fraction has non-finite entries"
    # range checks on the exact written values (before any rounding to binary floats)
    assert all(x >= 0 for r in bm for x in r), f"{ds}: response_matrix has negative entries"
    assert 0 <= kd <= 1, f"{ds}: damping outside [0, 1]"
    assert all(0 <= x <= 1 for x in ef), f"{ds}: endogenous_fraction outside [0, 1]"
    return (np.asarray([[float(x) for x in r] for r in bm]), float(kd), np.asarray([float(x) for x in ef]))


''' + s[c1:]

d0 = s.index("    def test_output_contract(self, results):")
d1 = s.index("class TestHidden1(_DatasetChecks):")
s = s[:d0] + '''    def test_output_contract(self, results):
        """Output JSON is an object with exactly the keys response_matrix (a list of 3 lists of 3 JSON
        numbers), damping (one JSON number) and endogenous_fraction (a list of 3 JSON numbers); strings and
        booleans are rejected; values finite, matrix entries non-negative, damping and fractions in [0, 1]
        (see _contract)."""
        _contract(results, self.ds)

    def test_response_matrix(self, results):
        """The output first passes the complete contract (_contract); then every entry of response_matrix is
        within TOL_A of A_X[i][j], the expected number of endogenous instrument-i trades whose parent is one
        given exogenous instrument-j trade."""
        A, _, _ = _contract(results, self.ds)
        truth = np.asarray(TRUTH[self.ds]["response_matrix"])
        err = np.abs(A - truth)
        i, j = np.unravel_index(np.argmax(err), err.shape)
        assert err.max() <= TOL_A, (f"{self.ds}: response_matrix[{i}][{j}] = {A[i, j]:.4f}, "
                                    f"abs error {err.max():.4f} > {TOL_A}")

    def test_damping(self, results):
        """The output first passes the complete contract (_contract); then damping is within TOL_K of the
        true damping factor kappa."""
        _, k, _ = _contract(results, self.ds)
        err = abs(k - TRUTH[self.ds]["damping"])
        assert err <= TOL_K, f"{self.ds}: damping = {k:.4f}, abs error {err:.4f} > {TOL_K}"

    def test_feedback_radius(self, results):
        """The output first passes the complete contract (_contract); then the spectral radius of the feedback
        matrix damping x response_matrix, recomputed here, is within TOL_RHO of the spectral radius of
        kappa A_X."""
        A, k, _ = _contract(results, self.ds)
        rho = float(np.max(np.abs(np.linalg.eigvals(k * A))))
        true_rho = TRUTH[self.ds]["feedback_radius"]
        assert math.isfinite(rho) and abs(rho - true_rho) <= TOL_RHO, (
            f"{self.ds}: feedback spectral radius {rho:.4f}, abs error {abs(rho - true_rho):.4f} > {TOL_RHO}")

    def test_endogenous_fraction(self, results):
        """The output first passes the complete contract (_contract); then every instrument's endogenous
        fraction is within TOL_F of the realised share of its recorded trades that are endogenous."""
        _, _, f = _contract(results, self.ds)
        truth = np.asarray(TRUTH[self.ds]["endogenous_fraction"])
        err = np.abs(f - truth)
        i = int(np.argmax(err))
        assert err.max() <= TOL_F, (f"{self.ds}: endogenous_fraction[{i}] = {f[i]:.4f}, "
                                    f"abs error {err.max():.4f} > {TOL_F}")


''' + s[d1:]
p.write_text(s, encoding="utf-8", newline="\n")
print("ported", p)
