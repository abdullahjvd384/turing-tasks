"""One-off: adapt the verifier template copy in tasks/task-393448/tests/test_state.py (dev helper, not shipped)."""
from pathlib import Path

p = Path(__file__).resolve().parents[2] / "tasks" / "task-393448" / "tests" / "test_state.py"
s = p.read_text(encoding="utf-8")


def R(a, b):
    global s
    assert a in s, a[:90]
    s = s.replace(a, b, 1)


R('"""Verifier for vocal-response-cascades.', '"""Verifier for hawk-alarm-silence.')
R("""  * response fraction of every species: within TOL_F (absolute)
The task passes only if every hidden dataset passes every check.
Tolerance rule (README.md, Verification): each tolerance is the smallest multiple of 0.005 that is at
least 1.25 x the worst absolute error of the correct methods over 60 fits (the reference on the six shipped
hidden files and three fresh realisations of each hidden specification; the structurally independent
comparator, the AR-level variant and the approximation-free variant on the shipped files and one fresh
realisation each; solution/evidence/calibration_table.txt):
A 1.25 x 0.0265 = 0.0331 -> 0.035; spectral radius 1.25 x 0.0219 = 0.0274 -> 0.030;
response fraction 1.25 x 0.0303 = 0.0379 -> 0.040.""",
  """  * answer share of every species label: within TOL_F (absolute)
  * seet-call share of all recorded calls: within TOL_S (absolute)
The task passes only if every hidden dataset passes every check.
Tolerance rule (README.md, Verification): TOLERANCE_RULE_PLACEHOLDER""")
R("""TOL_A = 0.035
TOL_RHO = 0.030
TOL_F = 0.040
""", """TOL_A = 0.035
TOL_RHO = 0.030
TOL_F = 0.040
TOL_S = 0.005
""")
R("""    {"response_matrix": ..., "response_matrix": ..., "response_fraction": ...} would look like an object with exactly the required keys.""",
  """    {"response_matrix": ..., "response_matrix": ..., "response_fraction": ..., "alarm_share": ...} would
    look like an object with exactly the required keys.""")
R("""            A, f = _contract(results, ds)
        except AssertionError as exc:""", """            A, f, sh = _contract(results, ds)
        except AssertionError as exc:""")
R("""                "response_fraction_max": float(np.abs(f - np.asarray(TRUTH[ds]["response_fraction"])).max())}""",
  """                "response_fraction_max": float(np.abs(f - np.asarray(TRUTH[ds]["response_fraction"])).max()),
                "alarm_share": abs(sh - TRUTH[ds]["alarm_share"])}""")
R('''    produced; it is a JSON object with exactly the keys response_matrix and response_fraction;
    response_matrix is a list of 3 lists of 3 JSON numbers and response_fraction a list of 3 JSON
    numbers (integers or decimal literals, never strings or booleans, checked before any conversion);
    every value is finite; response ratios are non-negative and fractions lie in [0, 1], both checked
    on the exact written value (so -1e-324, which a float would round to -0.0, is negative). Returns (A, f) only if''',
  '''    produced; it is a JSON object with exactly the keys response_matrix, response_fraction and
    alarm_share; response_matrix is a list of 3 lists of 3 JSON numbers, response_fraction a list of 3
    JSON numbers and alarm_share one JSON number (integers or decimal literals, never strings or booleans,
    checked before any conversion); every value is finite; matrix entries are non-negative, the fractions
    and the share lie in [0, 1], all checked on the exact written value (so -1e-324, which a float would
    round to -0.0, is negative). Returns (A, f, share) only if''')
R('''    expected = {"response_matrix", "response_fraction"}''',
  '''    expected = {"response_matrix", "response_fraction", "alarm_share"}''')
R('''    bm, ef = res["response_matrix"], res["response_fraction"]''',
  '''    bm, ef = res["response_matrix"], res["response_fraction"]
    sh = res["alarm_share"]''')
R('''    assert all(_finite(x) for x in ef), f"{ds}: response_fraction has non-finite entries"''',
  '''    assert all(_finite(x) for x in ef), f"{ds}: response_fraction has non-finite entries"
    assert _is_number(sh), f"{ds}: alarm_share must be a JSON number"
    assert _finite(sh), f"{ds}: alarm_share is not finite"''')
R('''    assert all(0 <= x <= 1 for x in ef), f"{ds}: response_fraction outside [0, 1]"
    return np.asarray([[float(x) for x in r] for r in bm]), np.asarray([float(x) for x in ef])''',
  '''    assert all(0 <= x <= 1 for x in ef), f"{ds}: response_fraction outside [0, 1]"
    assert 0 <= sh <= 1, f"{ds}: alarm_share outside [0, 1]"
    return np.asarray([[float(x) for x in r] for r in bm]), np.asarray([float(x) for x in ef]), float(sh)''')
R('''        """Output JSON is an object with exactly the keys response_matrix (a list of 3 lists of 3 JSON
        numbers) and response_fraction (a list of 3 JSON numbers); strings and booleans are rejected;
        values finite, response ratios non-negative, fractions in [0, 1] (see _contract)."""''',
  '''        """Output JSON is an object with exactly the keys response_matrix (a list of 3 lists of 3 JSON
        numbers), response_fraction (a list of 3 JSON numbers) and alarm_share (one JSON number); strings
        and booleans are rejected; values finite, matrix entries non-negative, fractions and the share in
        [0, 1] (see _contract)."""''')
R('''        """The output first passes the complete contract (_contract); then every entry of the response matrix is within TOL_A of the true expected number of
        species-i calls directly evoked by one species-j call."""
        A, _ = _contract(results, self.ds)''',
  '''        """The output first passes the complete contract (_contract); then every entry of the response matrix is
        within TOL_A of A[i][j], the expected number of species-i answers to one species-j contact call when no
        silence is in effect."""
        A, _, _ = _contract(results, self.ds)''')
R('''        of the true spectral radius."""
        A, _ = _contract(results, self.ds)''', '''        of the true spectral radius."""
        A, _, _ = _contract(results, self.ds)''')
R('''        """The output first passes the complete contract (_contract); then every species' response fraction is within TOL_F of the realised share of
        its recorded calls that were evoked by an earlier call."""
        _, f = _contract(results, self.ds)''',
  '''        """The output first passes the complete contract (_contract); then the response fraction of every species
        label is within TOL_F of the realised share of answers among the recorded calls with that label."""
        _, f, _ = _contract(results, self.ds)''')
R('''                                    f"abs error {err.max():.4f} > {TOL_F}")
''', '''                                    f"abs error {err.max():.4f} > {TOL_F}")

    def test_alarm_share(self, results):
        """The output first passes the complete contract (_contract); then alarm_share is within TOL_S of the
        realised share of seet alarm calls among all recorded calls."""
        _, _, sh = _contract(results, self.ds)
        truth = TRUTH[self.ds]["alarm_share"]
        assert abs(sh - truth) <= TOL_S, (f"{self.ds}: alarm_share = {sh:.5f}, abs error {abs(sh - truth):.5f} "
                                          f"> {TOL_S}")
''')
p.write_text(s, encoding="utf-8", newline="\n")
print("adapted")
