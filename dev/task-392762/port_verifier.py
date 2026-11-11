"""Adapt the verifier template's task-specific parts for #392762 (contract, checks, data files, docstrings).
Run once from the repository root on a fresh copy of dev/shared/verifier_template/test_state.py."""
from pathlib import Path

p = Path("tasks/task-392762/tests/test_state.py")
s = p.read_text(encoding="utf-8")


def rep(old, new):
    global s
    assert s.count(old) == 1, (old[:70], s.count(old))
    s = s.replace(old, new)


rep('"""Verifier for vocal-response-cascades.', '"""Verifier for anticipated-block-reflexivity.')
rep("""  * response matrix: every entry within TOL_A (absolute)
  * spectral radius of the submitted matrix (recomputed here): within TOL_RHO (absolute)
  * response fraction of every species: within TOL_F (absolute)""",
    """  * trade-level branching matrix: every entry within TOL_A (absolute)
  * spectral radius of the submitted matrix (recomputed here): within TOL_RHO (absolute)
  * endogenous fraction of every instrument: within TOL_F (absolute)
  * anticipatory fraction of every instrument: within TOL_AF (absolute)""")
rep("""least 1.25 x the worst absolute error of the correct methods over 60 fits (the reference on the six shipped
hidden files and three fresh realisations of each hidden specification; the structurally independent
comparator, the AR-level variant and the approximation-free variant on the shipped files and one fresh
realisation each; solution/evidence/calibration_table.txt):
A 1.25 x 0.0265 = 0.0331 -> 0.035; spectral radius 1.25 x 0.0219 = 0.0274 -> 0.030;
response fraction 1.25 x 0.0303 = 0.0379 -> 0.040.""",
    """least 1.25 x the worst absolute error of the correct methods (solution/evidence/calibration_table.txt):
@CALIBRATION@""")
rep("""TOL_A = 0.035
TOL_RHO = 0.030
TOL_F = 0.040
""", """TOL_A = @TOL_A@
TOL_RHO = @TOL_RHO@
TOL_F = @TOL_F@
TOL_AF = @TOL_AF@
""")
rep('''{"response_matrix": ..., "response_matrix": ..., "response_fraction": ...} would look like an object with exactly the required keys."""''',
    '''{"branching_matrix": ..., "branching_matrix": ..., "endogenous_fraction": ..., "anticipatory_fraction": ...} would
    look like an object with exactly the required keys."""''')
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
    """            A, f, a = _contract(results, ds)
        except AssertionError as exc:
            rec["contract"] = str(exc)
        else:
            rho = float(np.max(np.abs(np.linalg.eigvals(A))))
            rec["contract"] = "ok"
            rec["abs_error"] = {
                "branching_matrix_max": float(np.abs(A - np.asarray(TRUTH[ds]["branching_matrix"])).max()),
                "spectral_radius": abs(rho - TRUTH[ds]["spectral_radius"]),
                "endogenous_fraction_max": float(np.abs(f - np.asarray(TRUTH[ds]["endogenous_fraction"])).max()),
                "anticipatory_fraction_max": float(np.abs(a - np.asarray(TRUTH[ds]["anticipatory_fraction"])).max())}""")

CONTRACT = '''def _vector(res, ds, key):
    """A list of D JSON numbers (type checks only, before any conversion)."""
    v = res[key]
    assert isinstance(v, list) and len(v) == D, f"{ds}: {key} must be a list of {D} numbers"
    assert all(_is_number(x) for x in v), f"{ds}: {key} entries must be JSON numbers"
    return v


def _contract(results, ds):
    """The complete output contract, checked in this order before any value is used: an output was
    produced; it is a JSON object with exactly the keys branching_matrix, endogenous_fraction and
    anticipatory_fraction; branching_matrix is a list of 3 lists of 3 JSON numbers, each fraction key a
    list of 3 JSON numbers (integers or decimal literals, never strings or booleans, checked before any
    conversion); every value is finite; matrix entries are non-negative, fractions lie in [0, 1] and the
    two fractions of one instrument sum to at most 1, all checked on the exact written values (so
    -1e-324, which a float would round to -0.0, is negative). Returns (A, f, a) only if every check holds.
    Every test that grades accuracy calls this first, so no correctness comparison ever runs on a
    non-conforming artifact."""
    res, log = results[ds]
    assert res is not None, f"{ds}: estimator produced no usable output: {log}"
    assert isinstance(res, dict), f"{ds}: top-level JSON must be an object"
    expected = {"branching_matrix", "endogenous_fraction", "anticipatory_fraction"}
    assert set(res) == expected, (f"{ds}: keys must be exactly {sorted(expected)}; "
                                  f"missing {sorted(expected - set(res))}, extra {sorted(set(res) - expected)}")
    bm = res["branching_matrix"]
    assert isinstance(bm, list) and len(bm) == D and all(isinstance(r, list) and len(r) == D for r in bm), \\
        f"{ds}: branching_matrix must be a list of {D} lists of {D} numbers"
    assert all(_is_number(x) for r in bm for x in r), f"{ds}: branching_matrix entries must be JSON numbers"
    ef = _vector(res, ds, "endogenous_fraction")
    af = _vector(res, ds, "anticipatory_fraction")
    assert all(_finite(x) for r in bm for x in r), f"{ds}: branching_matrix has non-finite entries"
    assert all(_finite(x) for x in ef), f"{ds}: endogenous_fraction has non-finite entries"
    assert all(_finite(x) for x in af), f"{ds}: anticipatory_fraction has non-finite entries"
    # range checks on the exact written values (before any rounding to binary floats)
    assert all(x >= 0 for r in bm for x in r), f"{ds}: branching_matrix has negative entries"
    assert all(0 <= x <= 1 for x in ef), f"{ds}: endogenous_fraction outside [0, 1]"
    assert all(0 <= x <= 1 for x in af), f"{ds}: anticipatory_fraction outside [0, 1]"
    assert all(x + y <= 1 for x, y in zip(ef, af)), f"{ds}: endogenous plus anticipatory fraction exceeds 1"
    return (np.asarray([[float(x) for x in r] for r in bm]), np.asarray([float(x) for x in ef]),
            np.asarray([float(x) for x in af]))


'''

CHECKS = '''    def test_output_contract(self, results):
        """Output JSON is an object with exactly the keys branching_matrix (a list of 3 lists of 3 JSON
        numbers), endogenous_fraction and anticipatory_fraction (each a list of 3 JSON numbers); strings and
        booleans are rejected; values finite, matrix entries non-negative, fractions in [0, 1], the two
        fractions of an instrument summing to at most 1 (see _contract)."""
        _contract(results, self.ds)

    def test_branching_matrix(self, results):
        """The output first passes the complete contract (_contract); then every entry of the branching
        matrix is within TOL_A of the true expected number of endogenous instrument-i trades whose parent is
        one given instrument-j trade (every trade of each evoked decision counted)."""
        A = _contract(results, self.ds)[0]
        truth = np.asarray(TRUTH[self.ds]["branching_matrix"])
        err = np.abs(A - truth)
        i, j = np.unravel_index(np.argmax(err), err.shape)
        assert err.max() <= TOL_A, (f"{self.ds}: branching_matrix[{i}][{j}] = {A[i, j]:.4f}, "
                                    f"abs error {err.max():.4f} > {TOL_A}")

    def test_spectral_radius(self, results):
        """The output first passes the complete contract (_contract); then the spectral radius recomputed
        from the submitted branching matrix is within TOL_RHO of the true spectral radius."""
        A = _contract(results, self.ds)[0]
        rho = float(np.max(np.abs(np.linalg.eigvals(A))))
        true_rho = TRUTH[self.ds]["spectral_radius"]
        assert math.isfinite(rho) and abs(rho - true_rho) <= TOL_RHO, (
            f"{self.ds}: spectral radius {rho:.4f}, abs error {abs(rho - true_rho):.4f} > {TOL_RHO}")

    def test_endogenous_fraction(self, results):
        """The output first passes the complete contract (_contract); then every instrument's endogenous
        fraction is within TOL_F of the realised share of its recorded trades that belong to evoked
        decisions."""
        f = _contract(results, self.ds)[1]
        truth = np.asarray(TRUTH[self.ds]["endogenous_fraction"])
        err = np.abs(f - truth)
        i = int(np.argmax(err))
        assert err.max() <= TOL_F, (f"{self.ds}: endogenous_fraction[{i}] = {f[i]:.4f}, "
                                    f"abs error {err.max():.4f} > {TOL_F}")

    def test_anticipatory_fraction(self, results):
        """The output first passes the complete contract (_contract); then every instrument's anticipatory
        fraction is within TOL_AF of the realised share of its recorded trades that are anticipatory trades
        (single-trade decisions caused by a later exogenous block)."""
        a = _contract(results, self.ds)[2]
        truth = np.asarray(TRUTH[self.ds]["anticipatory_fraction"])
        err = np.abs(a - truth)
        i = int(np.argmax(err))
        assert err.max() <= TOL_AF, (f"{self.ds}: anticipatory_fraction[{i}] = {a[i]:.4f}, "
                                     f"abs error {err.max():.4f} > {TOL_AF}")


'''

i0 = s.index("def _contract(results, ds):"); i1 = s.index("def test_graded_offline(offline):")
s = s[:i0] + CONTRACT + s[i1:]
i0 = s.index("    def test_output_contract(self, results):"); i1 = s.index("class TestHidden1(_DatasetChecks):")
s = s[:i0] + CHECKS + s[i1:]
left = [l for l in s.splitlines() if "response" in l or "species" in l]
assert not left, left[:5]
p.write_text(s, encoding="utf-8", newline="\n")
print("ok")
