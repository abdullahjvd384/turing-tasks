"""One-off port of dev/shared/verifier_template/test_state.py to #393445 (run once from tasks/task-393445/tests)."""
p = 'test_state.py'
s = open(p, encoding='utf-8').read()


def rep(a, b, count=1):
    global s
    assert s.count(a) == count, (s.count(a), a[:80])
    s = s.replace(a, b)


start = s.index('"""Verifier for'); end = s.index('Grading is offline:')
s = s[:start] + '''"""Verifier for hedge-burst-reflexivity (#393445).

The submitted estimator (/root/estimator/estimate.py) is executed on hidden datasets that are
drawn from the same generative family as the development datasets but with different
parameters. Its estimates are compared with the ground truth known by construction
(tests/generate_data.py, seeded simulation; nothing is fitted):
  * trade-level branching matrix: every entry within TOL_A (absolute)
  * spectral radius of the submitted matrix (recomputed here): within TOL_RHO (absolute)
  * endogenous fraction of every instrument: within TOL_F of the realised share (absolute)
  * fast share of the decisions evoked by a trade of each instrument: within TOL_S (absolute)
The task passes only if every hidden dataset passes every check.
Tolerance rule (README.md, Verification; solution/evidence/calibration_table.txt): each tolerance is the
smallest multiple of 0.005 that is at least 1.25 x the worst absolute error of the correct methods over the
calibration fits. CALIBRATION PENDING: the values below are placeholders until the calibration is run.
''' + s[end:]
rep('TOL_A = 0.035\nTOL_RHO = 0.030\nTOL_F = 0.040\n',
    'TOL_A = 0.035     # CALIBRATION PENDING\nTOL_RHO = 0.030\nTOL_F = 0.040\nTOL_S = 0.060\n')
rep('for name in ("calls.csv", "record.csv"):', 'for name in ("trades.csv", "record.csv"):')
rep('{"response_matrix": ..., "response_matrix": ..., "response_fraction": ...} would look like an object with exactly the required keys.',
    '{"branching_matrix": ..., "branching_matrix": ..., "endogenous_fraction": ..., "fast_share": ...} would look like an\n    object with exactly the required keys.')
rep('''            A, f = _contract(results, ds)
        except AssertionError as exc:''', '''            A, f, sh = _contract(results, ds)
        except AssertionError as exc:''')
rep('''                "response_matrix_max": float(np.abs(A - np.asarray(TRUTH[ds]["response_matrix"])).max()),
                "spectral_radius": abs(rho - TRUTH[ds]["spectral_radius"]),
                "response_fraction_max": float(np.abs(f - np.asarray(TRUTH[ds]["response_fraction"])).max())}''',
    '''                "branching_matrix_max": float(np.abs(A - np.asarray(TRUTH[ds]["branching_matrix"])).max()),
                "spectral_radius": abs(rho - TRUTH[ds]["spectral_radius"]),
                "endogenous_fraction_max": float(np.abs(f - np.asarray(TRUTH[ds]["endogenous_fraction"])).max()),
                "fast_share_max": float(np.abs(sh - np.asarray(TRUTH[ds]["fast_share"])).max())}''')

a = s.index('def _contract(results, ds):'); b = s.index('def test_graded_offline(offline):')
s = s[:a] + '''def _contract(results, ds):
    """The complete output contract, checked in this order before any value is used: an output was
    produced; it is a JSON object with exactly the keys branching_matrix, endogenous_fraction and
    fast_share; branching_matrix is a list of 3 lists of 3 JSON numbers, endogenous_fraction and
    fast_share lists of 3 JSON numbers (integers or decimal literals, never strings or booleans, checked
    before any conversion); every value is finite; matrix entries are non-negative and fractions and
    shares lie in [0, 1], all checked on the exact written value (so -1e-324, which a float would round
    to -0.0, is negative). Returns (A, f, s) only if every check holds. Every test that grades accuracy
    calls this first, so no correctness comparison ever runs on a non-conforming artifact."""
    res, log = results[ds]
    assert res is not None, f"{ds}: estimator produced no usable output: {log}"
    assert isinstance(res, dict), f"{ds}: top-level JSON must be an object"
    expected = {"branching_matrix", "endogenous_fraction", "fast_share"}
    assert set(res) == expected, (f"{ds}: keys must be exactly {sorted(expected)}; "
                                  f"missing {sorted(expected - set(res))}, extra {sorted(set(res) - expected)}")
    bm, ef, fs = res["branching_matrix"], res["endogenous_fraction"], res["fast_share"]
    assert isinstance(bm, list) and len(bm) == D and all(isinstance(r, list) and len(r) == D for r in bm), \\
        f"{ds}: branching_matrix must be a list of {D} lists of {D} numbers"
    assert all(_is_number(x) for r in bm for x in r), f"{ds}: branching_matrix entries must be JSON numbers"
    for key, v in (("endogenous_fraction", ef), ("fast_share", fs)):
        assert isinstance(v, list) and len(v) == D, f"{ds}: {key} must be a list of {D} numbers"
        assert all(_is_number(x) for x in v), f"{ds}: {key} entries must be JSON numbers"
    assert all(_finite(x) for r in bm for x in r), f"{ds}: branching_matrix has non-finite entries"
    assert all(_finite(x) for x in ef + fs), f"{ds}: endogenous_fraction or fast_share has non-finite entries"
    # range checks on the exact written values (before any rounding to binary floats)
    assert all(x >= 0 for r in bm for x in r), f"{ds}: branching_matrix has negative entries"
    assert all(0 <= x <= 1 for x in ef), f"{ds}: endogenous_fraction outside [0, 1]"
    assert all(0 <= x <= 1 for x in fs), f"{ds}: fast_share outside [0, 1]"
    return (np.asarray([[float(x) for x in r] for r in bm]), np.asarray([float(x) for x in ef]),
            np.asarray([float(x) for x in fs]))


''' + s[b:]

a = s.index('    def test_output_contract(self, results):'); b = s.index('class TestHidden1(_DatasetChecks):')
s = s[:a] + '''    def test_output_contract(self, results):
        """Output JSON is an object with exactly the keys branching_matrix (a list of 3 lists of 3 JSON
        numbers), endogenous_fraction and fast_share (lists of 3 JSON numbers); strings and booleans are
        rejected; values finite, matrix entries non-negative, fractions and shares in [0, 1] (see _contract)."""
        _contract(results, self.ds)

    def test_branching_matrix(self, results):
        """The output first passes the complete contract (_contract); then every entry of the branching
        matrix is within TOL_A of the true expected number of endogenous instrument-i trades whose parent is
        one given instrument-j trade (every trade of each evoked decision counted)."""
        A, _, _ = _contract(results, self.ds)
        truth = np.asarray(TRUTH[self.ds]["branching_matrix"])
        err = np.abs(A - truth)
        i, j = np.unravel_index(np.argmax(err), err.shape)
        assert err.max() <= TOL_A, (f"{self.ds}: branching_matrix[{i}][{j}] = {A[i, j]:.4f}, "
                                    f"abs error {err.max():.4f} > {TOL_A}")

    def test_spectral_radius(self, results):
        """The output first passes the complete contract (_contract); then the spectral radius recomputed
        from the submitted branching matrix is within TOL_RHO of the true spectral radius."""
        A, _, _ = _contract(results, self.ds)
        rho = float(np.max(np.abs(np.linalg.eigvals(A))))
        true_rho = TRUTH[self.ds]["spectral_radius"]
        assert math.isfinite(rho) and abs(rho - true_rho) <= TOL_RHO, (
            f"{self.ds}: spectral radius {rho:.4f}, abs error {abs(rho - true_rho):.4f} > {TOL_RHO}")

    def test_endogenous_fraction(self, results):
        """The output first passes the complete contract (_contract); then every instrument's endogenous
        fraction is within TOL_F of the realised share of its recorded trades that belong to evoked
        decisions."""
        _, f, _ = _contract(results, self.ds)
        truth = np.asarray(TRUTH[self.ds]["endogenous_fraction"])
        err = np.abs(f - truth)
        i = int(np.argmax(err))
        assert err.max() <= TOL_F, (f"{self.ds}: endogenous_fraction[{i}] = {f[i]:.4f}, "
                                    f"abs error {err.max():.4f} > {TOL_F}")

    def test_fast_share(self, results):
        """The output first passes the complete contract (_contract); then, for every parent instrument j,
        the fast share is within TOL_S of the true share of fast reactions among the decisions evoked by one
        instrument-j trade."""
        _, _, sh = _contract(results, self.ds)
        truth = np.asarray(TRUTH[self.ds]["fast_share"])
        err = np.abs(sh - truth)
        j = int(np.argmax(err))
        assert err.max() <= TOL_S, (f"{self.ds}: fast_share[{j}] = {sh[j]:.4f}, "
                                    f"abs error {err.max():.4f} > {TOL_S}")


''' + s[b:]
open(p, 'w', encoding='utf-8', newline='\n').write(s)
print("ported")
