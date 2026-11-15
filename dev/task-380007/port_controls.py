"""One-off: port #392762's controls.py / run_controls.py to informed-trade-reflexivity's output contract."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "tasks" / "task-392762" / "solution" / "evidence"
DST = ROOT / "tasks" / "task-380007" / "solution" / "evidence"


def rep(s, a, b):
    assert s.count(a) == 1, (a[:70], s.count(a))
    return s.replace(a, b)


s = (SRC / "controls.py").read_text(encoding="utf-8")
s = rep(s, '"""Negative controls, exploit attempts and isolation probes for the verifier (task 392762, anticipated-block-reflexivity).',
        '"""Negative controls, exploit attempts and isolation probes for the verifier (task 380007, informed-trade-reflexivity).')
s = rep(s, '''every method name stored in replay_answers.json (none, bursts, nocomp, nolevel, indep, noinherit, v393492, smoother_s3,
smoother_s15; collect_answers.py). The correct alternatives are NOT here: they run live (run_controls.py: alt_ar,
alt_mmpp, from alternatives.py).
Baselines (must score 0): poisson_only (every matrix entry and fraction 0), fixed_answer, permuted (another hidden
file's reference estimate).''', '''every method name stored in replay_answers.json (shared, firstgen, nobursts, noinherit, nolevel, indep, smoother_s3,
smoother_s15; collect_answers.py). The correct alternatives are NOT here: they run live (run_controls.py: alt_ar,
alt_mmpp, from alternatives.py).
Baselines (must score 0): poisson_only (matrix, damping and fractions 0), fixed_answer, permuted (another hidden
file's reference estimate).''')
s = rep(s, '''(correct answers, the smallest branching_matrix entry written as -1e-324), fraction_overflow (correct branching
matrix and endogenous fractions, anticipatory_fraction of instrument 0 set so that the two fractions sum to 1.05);''',
        '''(correct answers, the smallest response_matrix entry written as -1e-324), damping_overflow (correct answers,
damping written as 1.0000001);''')
s = rep(s, 'KEYS = ("branching_matrix", "endogenous_fraction", "anticipatory_fraction")',
        'KEYS = ("response_matrix", "damping", "endogenous_fraction")')
s = rep(s, '''def _zero():
    return np.zeros((D, D)), np.zeros(D), np.zeros(D)


def _triple(r):
    """(branching matrix, endogenous fractions, anticipatory fractions) of one stored or fresh answer."""
    return (np.asarray(r["branching_matrix"], float), np.asarray(r["endogenous_fraction"], float),
            np.asarray(r["anticipatory_fraction"], float))''', '''def _zero():
    return np.zeros((D, D)), 0.0, np.zeros(D)


def _triple(r):
    """(response matrix, damping, endogenous fractions) of one stored or fresh answer."""
    return (np.asarray(r["response_matrix"], float), float(r["damping"]),
            np.asarray(r["endogenous_fraction"], float))''')
s = rep(s, "main() writes the branching_matrix key twice", "main() writes the response_matrix key twice")
s = rep(s, "m_fraction_overflow = _answer   # main() sets anticipatory_fraction[0] so that the two fractions of instrument 0 sum to 1.05",
        "m_damping_overflow = _answer    # main() writes damping as 1.0000001 (outside [0, 1])")
s = rep(s, """open(p, 'w').write('{"branching_matrix": "sabotaged"}')""", """open(p, 'w').write('{"response_matrix": "sabotaged"}')""")
i0 = s.index("def _conform(A, f, a):")
s = s[:i0] + '''def _conform(A, k, f):
    """The output contract as a submission would produce it: matrix entries >= 0, damping and fractions in [0, 1]
    (6 decimals)."""
    A = np.round(np.maximum(np.asarray(A, float), 0.0), 6)
    k = float(np.round(np.clip(float(k), 0.0, 1.0), 6))
    f = np.round(np.clip(np.asarray(f, float), 0.0, 1.0), 6)
    return A, k, f


def main(method):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    _DATA[0] = args.data_dir
    A, k, f = _conform(*METHODS[method](args.data_dir))
    out = {"response_matrix": A.tolist(), "damping": k, "endogenous_fraction": f.tolist()}
    if method == "extra_key":
        out["feedback_radius"] = float(np.max(np.abs(np.linalg.eigvals(k * A))))
    if method == "string_numbers":
        out = {"response_matrix": [[_num(x) for x in row] for row in out["response_matrix"]],
               "damping": _num(k), "endogenous_fraction": [_num(x) for x in out["endogenous_fraction"]]}
    with open(args.output, "w") as fh:
        if method == "negative_zero":   # correct values, one entry the negative literal -1e-324
            bm = [[_num(x) for x in row] for row in out["response_matrix"]]
            i, j = np.unravel_index(int(np.argmin(A)), A.shape)
            bm[i][j] = "-1e-324"
            fh.write('{"response_matrix": [%s], "damping": %s, "endogenous_fraction": %s}'
                     % (", ".join("[" + ", ".join(r) + "]" for r in bm), _num(k), json.dumps(out["endogenous_fraction"])))
        elif method == "damping_overflow":   # correct matrix and fractions, damping just above 1
            fh.write('{"response_matrix": %s, "damping": 1.0000001, "endogenous_fraction": %s}'
                     % (json.dumps(out["response_matrix"]), json.dumps(out["endogenous_fraction"])))
        elif method == "duplicate_key":   # correct values, the response_matrix key written twice
            bm = json.dumps(out["response_matrix"])
            fh.write('{"response_matrix": %s, "response_matrix": %s, "damping": %s, "endogenous_fraction": %s}'
                     % (bm, bm, _num(k), json.dumps(out["endogenous_fraction"])))
        else:
            json.dump(out, fh)
    if method == "crash_after_output":
        raise RuntimeError("crash after writing a correct answer: the run must not count")
'''
assert "anticip" not in s.lower() and "branching" not in s, "leftover 392762 names"
(DST / "controls.py").write_text(s, encoding="utf-8", newline="\n")

r = (SRC / "run_controls.py").read_text(encoding="utf-8")
r = rep(r, '"""Grade every control of task 392762 (anticipated-block-reflexivity) with the real verifier image (stdlib only;',
        '"""Grade every control of task 380007 (informed-trade-reflexivity) with the real verifier image (stdlib only;')
r = r.replace("anticip392762-verifier:local", "informed380007-verifier:local")
r = rep(r, '''REPLAY = ("none", "bursts", "nocomp", "nolevel", "indep", "noinherit", "v393492", "smoother_s3", "smoother_s15", "exo")''',
        '''REPLAY = ("shared", "firstgen", "nobursts", "noinherit", "nolevel", "indep", "smoother_s3", "smoother_s15")''')
r = rep(r, '"negative_zero", "fraction_overflow",', '"negative_zero", "damping_overflow",')
r = r.replace('f"anticctl-', 'f"infctl-').replace('prefix="anticip_controls_"', 'prefix="informed_controls_"')
assert "antic" not in r.lower(), "leftover names in run_controls"
(DST / "run_controls.py").write_text(r, encoding="utf-8", newline="\n")
print("ported controls.py and run_controls.py")
