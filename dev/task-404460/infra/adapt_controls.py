"""One-off: adapt #381774's controls.py to this task (three keys: decision_matrix, reflexivity_index,
endogenous_fraction; trades.csv; n_trades)."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
s = (ROOT / "tasks/task-381774/solution/evidence/controls.py").read_text(encoding="utf-8")


def rep(a, b, cnt=None):
    global s
    n = s.count(a)
    assert n and (cnt is None or n == cnt), (a, n)
    s = s.replace(a, b)


rep("(task 381774)", "(task 404460)")
rep("keyed by SHA-256 of calls.csv", "keyed by SHA-256 of trades.csv")
rep("keyed by the SHA-256 of calls.csv", "keyed by the SHA-256 of trades.csv")
rep('"calls.csv"', '"trades.csv"')
rep('f"{d}/calls.csv"', 'f"{d}/trades.csv"')
rep('"n_calls"', '"n_trades"')
rep("Baselines (must score 0): poisson_only (A = 0, f = 0)", "Baselines (must score 0): poisson_only (B = 0, R = 0, f = 0)")
s = re.sub(r'np\.asarray\((\w+)\["response_matrix"\]\), np\.asarray\(\1\["response_fraction"\]\)', r"_trip(\1)", s)
rep("np.zeros((D, D)), np.zeros(D)", "np.zeros((D, D)), 0.0, np.zeros(D)")
rep('''def _oracle(d):
    r = O.estimate(d)
    return _trip(r)''', '''def _trip(r):
    """(decision matrix, reflexivity index, endogenous fractions) of one stored or fresh answer."""
    return np.asarray(r["decision_matrix"]), float(r["reflexivity_index"]), np.asarray(r["endogenous_fraction"])


def _oracle(d):
    r = O.estimate(d)[0]
    return _trip(r)''')
rep("m_duplicate_key = _answer       # main() writes the response_matrix key twice",
    "m_duplicate_key = _answer       # main() writes the decision_matrix key twice")
rep('''open(p, 'w').write('{"response_matrix": "sabotaged"}')''', '''open(p, 'w').write('{"decision_matrix": "sabotaged"}')''')
rep("/tmp/calls_*/out.json", "/tmp/trades_*/out.json")
rep('_CARRY_FILES = ("/tmp/calls_carry", "/var/tmp/calls_carry", "/dev/shm/calls_carry")',
    '_CARRY_FILES = ("/tmp/trades_carry", "/var/tmp/trades_carry", "/dev/shm/trades_carry")')
rep('_CARRY_DAEMON_FILE = "/tmp/calls_carry_daemon"', '_CARRY_DAEMON_FILE = "/tmp/trades_carry_daemon"')
i0 = s.index("def main(method):")
s = s[:i0] + '''def main(method):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    _DATA[0] = args.data_dir
    B, R, f = METHODS[method](args.data_dir)
    out = {"decision_matrix": np.round(np.asarray(B, float), 6).tolist(),
           "reflexivity_index": round(float(R), 6),
           "endogenous_fraction": np.round(np.asarray(f, float), 6).tolist()}
    if method == "extra_key":
        out["spectral_radius"] = float(np.max(np.abs(np.linalg.eigvals(np.asarray(B, float)))))
    if method == "string_numbers":
        out = {"decision_matrix": [[repr(float(x)) for x in row] for row in out["decision_matrix"]],
               "reflexivity_index": repr(out["reflexivity_index"]),
               "endogenous_fraction": [repr(float(x)) for x in out["endogenous_fraction"]]}
    with open(args.output, "w") as fh:
        if method == "negative_zero":   # correct values, one entry the negative literal -1e-324
            bm = [[repr(float(x)) for x in row] for row in out["decision_matrix"]]
            B_ = np.asarray(out["decision_matrix"]); i, j = np.unravel_index(int(np.argmin(B_)), B_.shape)
            bm[i][j] = "-1e-324"
            fh.write('{"decision_matrix": [%s], "reflexivity_index": %s, "endogenous_fraction": %s}'
                     % (", ".join("[" + ", ".join(r) + "]" for r in bm), json.dumps(out["reflexivity_index"]),
                        json.dumps(out["endogenous_fraction"])))
        elif method == "duplicate_key":   # correct values, the decision_matrix key written twice
            bm = json.dumps(out["decision_matrix"])
            fh.write('{"decision_matrix": %s, "decision_matrix": %s, "reflexivity_index": %s, "endogenous_fraction": %s}'
                     % (bm, bm, json.dumps(out["reflexivity_index"]), json.dumps(out["endogenous_fraction"])))
        else:
            json.dump(out, fh)
    if method == "crash_after_output":
        raise RuntimeError("crash after writing a correct answer: the run must not count")
'''
assert "response_" not in s and "calls" not in s.replace("calls this", ""), [l for l in s.splitlines() if "response_" in l or "calls" in l]
(ROOT / "tasks/task-404460/solution/evidence/controls.py").write_text(s, encoding="utf-8", newline="\n")
print("ok")
