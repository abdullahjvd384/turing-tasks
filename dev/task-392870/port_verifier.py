"""One-off: adapt the copied verifier template (tests/test_state.py) to news-spike-reflexivity's contract."""
import sys
from pathlib import Path

p = Path(sys.argv[1])
s = p.read_text(encoding="utf-8")


def rep(old, new):
    global s
    assert s.count(old) == 1, (old[:70], s.count(old))
    s = s.replace(old, new)


head_old = s[:s.index("Grading is offline:")]
head_new = '''"""Verifier for news-spike-reflexivity.

The submitted estimator (/root/estimator/estimate.py) is executed on hidden datasets that are
drawn from the same generative family as the development datasets but with different
parameters. Its estimates are compared with the ground truth known by construction
(tests/generate_data.py, seeded simulation; nothing is fitted):
  * trade-level branching matrix A = (I + M) B: every entry within TOL_A (absolute)
  * spectral radius of the submitted matrix (recomputed here): within TOL_RHO (absolute)
  * endogenous fraction of every instrument: within TOL_F (absolute)
  * news fraction of every instrument (share of its trades that belong to news-driven decisions): within TOL_N
    (absolute)
The reward is 1 only if every hidden dataset passes every check.
Tolerance rule (README.md, Verification): PROVISIONAL values, set before calibration; replaced by the
calibration rule and its arithmetic (solution/evidence/calibration_table.txt) before upload.
'''
s = s.replace(head_old, head_new)
rep('''TOL_A = 0.035
TOL_RHO = 0.030
TOL_F = 0.040''', '''TOL_A = 0.060          # PROVISIONAL (before calibration)
TOL_RHO = 0.040        # PROVISIONAL
TOL_F = 0.040          # PROVISIONAL
TOL_N = 0.040          # PROVISIONAL''')
rep('''    {"response_matrix": ..., "response_matrix": ..., "response_fraction": ...} would look like an object with exactly the required keys."""''',
    '''    {"branching_matrix": ..., "branching_matrix": ..., "endogenous_fraction": ..., "news_fraction": ...} would look
    like an object with exactly the required keys."""''')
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
    '''            A, f, n = _contract(results, ds)
        except AssertionError as exc:
            rec["contract"] = str(exc)
        else:
            rho = float(np.max(np.abs(np.linalg.eigvals(A))))
            rec["contract"] = "ok"
            rec["abs_error"] = {
                "branching_matrix_max": float(np.abs(A - np.asarray(TRUTH[ds]["branching_matrix"])).max()),
                "spectral_radius": abs(rho - TRUTH[ds]["spectral_radius"]),
                "endogenous_fraction_max": float(np.abs(f - np.asarray(TRUTH[ds]["endogenous_fraction"])).max()),
                "news_fraction_max": float(np.abs(n - np.asarray(TRUTH[ds]["news_fraction"])).max())}''')

c0 = s.index("def _contract(results, ds):")
c1 = s.index("def test_graded_offline(offline):")
s = s[:c0] + '''def _contract(results, ds):
    """The complete output contract, checked in this order before any value is used: an output was
    produced; it is a JSON object with exactly the keys branching_matrix, endogenous_fraction and news_fraction;
    branching_matrix is a list of 3 lists of 3 JSON numbers and each fraction key a list of 3 JSON numbers
    (integers or decimal literals, never strings or booleans, checked before any conversion); every value is
    finite; matrix entries are non-negative and every fraction lies in [0, 1], all checked on the exact written
    value (so -1e-324, which a float would round to -0.0, is negative). Returns (A, f, n) only if every check
    holds. Every test that grades accuracy calls this first, so no correctness comparison ever runs on a
    non-conforming artifact."""
    res, log = results[ds]
    assert res is not None, f"{ds}: estimator produced no usable output: {log}"
    assert isinstance(res, dict), f"{ds}: top-level JSON must be an object"
    expected = {"branching_matrix", "endogenous_fraction", "news_fraction"}
    assert set(res) == expected, (f"{ds}: keys must be exactly {sorted(expected)}; "
                                  f"missing {sorted(expected - set(res))}, extra {sorted(set(res) - expected)}")
    bm, ef, nf = res["branching_matrix"], res["endogenous_fraction"], res["news_fraction"]
    assert isinstance(bm, list) and len(bm) == D and all(isinstance(r, list) and len(r) == D for r in bm), \\
        f"{ds}: branching_matrix must be a list of {D} lists of {D} numbers"
    assert all(_is_number(x) for r in bm for x in r), f"{ds}: branching_matrix entries must be JSON numbers"
    for key, v in (("endogenous_fraction", ef), ("news_fraction", nf)):
        assert isinstance(v, list) and len(v) == D, f"{ds}: {key} must be a list of {D} numbers"
        assert all(_is_number(x) for x in v), f"{ds}: {key} entries must be JSON numbers"
    assert all(_finite(x) for r in bm for x in r), f"{ds}: branching_matrix has non-finite entries"
    assert all(_finite(x) for x in ef), f"{ds}: endogenous_fraction has non-finite entries"
    assert all(_finite(x) for x in nf), f"{ds}: news_fraction has non-finite entries"
    # range checks on the exact written values (before any rounding to binary floats)
    assert all(x >= 0 for r in bm for x in r), f"{ds}: branching_matrix has negative entries"
    assert all(0 <= x <= 1 for x in ef), f"{ds}: endogenous_fraction outside [0, 1]"
    assert all(0 <= x <= 1 for x in nf), f"{ds}: news_fraction outside [0, 1]"
    return (np.asarray([[float(x) for x in r] for r in bm]), np.asarray([float(x) for x in ef]),
            np.asarray([float(x) for x in nf]))


''' + s[c1:]

d0 = s.index("    def test_output_contract(self, results):")
d1 = s.index("class TestHidden1(_DatasetChecks):")
s = s[:d0] + '''    def test_output_contract(self, results):
        """Output JSON is an object with exactly the keys branching_matrix (a list of 3 lists of 3 JSON numbers),
        endogenous_fraction and news_fraction (each a list of 3 JSON numbers); strings and booleans are rejected;
        values finite, matrix entries non-negative, fractions in [0, 1] (see _contract)."""
        _contract(results, self.ds)

    def test_branching_matrix(self, results):
        """The output first passes the complete contract (_contract); then every entry of branching_matrix is
        within TOL_A of A[i][j], the expected number of endogenous instrument-i trades (every trade of every
        evoked decision) whose parent is one given instrument-j trade."""
        A, _, _ = _contract(results, self.ds)
        truth = np.asarray(TRUTH[self.ds]["branching_matrix"])
        err = np.abs(A - truth)
        i, j = np.unravel_index(np.argmax(err), err.shape)
        assert err.max() <= TOL_A, (f"{self.ds}: branching_matrix[{i}][{j}] = {A[i, j]:.4f}, "
                                    f"abs error {err.max():.4f} > {TOL_A}")

    def test_spectral_radius(self, results):
        """The output first passes the complete contract (_contract); then the spectral radius recomputed from
        the submitted branching_matrix is within TOL_RHO of the spectral radius of A."""
        A, _, _ = _contract(results, self.ds)
        rho = float(np.max(np.abs(np.linalg.eigvals(A))))
        true_rho = TRUTH[self.ds]["spectral_radius"]
        assert math.isfinite(rho) and abs(rho - true_rho) <= TOL_RHO, (
            f"{self.ds}: spectral radius {rho:.4f}, abs error {abs(rho - true_rho):.4f} > {TOL_RHO}")

    def test_endogenous_fraction(self, results):
        """The output first passes the complete contract (_contract); then every instrument's endogenous
        fraction is within TOL_F of the realised share of its recorded trades that are endogenous."""
        _, f, _ = _contract(results, self.ds)
        truth = np.asarray(TRUTH[self.ds]["endogenous_fraction"])
        err = np.abs(f - truth)
        i = int(np.argmax(err))
        assert err.max() <= TOL_F, (f"{self.ds}: endogenous_fraction[{i}] = {f[i]:.4f}, "
                                    f"abs error {err.max():.4f} > {TOL_F}")

    def test_news_fraction(self, results):
        """The output first passes the complete contract (_contract); then every instrument's news fraction is
        within TOL_N of the realised share of its recorded trades that belong to news-driven decisions."""
        _, _, n = _contract(results, self.ds)
        truth = np.asarray(TRUTH[self.ds]["news_fraction"])
        err = np.abs(n - truth)
        i = int(np.argmax(err))
        assert err.max() <= TOL_N, (f"{self.ds}: news_fraction[{i}] = {n[i]:.4f}, "
                                    f"abs error {err.max():.4f} > {TOL_N}")


''' + s[d1:]
p.write_text(s, encoding="utf-8", newline="\n")
print("ported", p)
