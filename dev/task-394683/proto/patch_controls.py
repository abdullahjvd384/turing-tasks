"""Adapt the control harness copied from task 393492 to task 394683's output contract."""
import ast
from pathlib import Path

T = Path(__file__).resolve().parents[3] / "tasks/task-394683/solution/evidence"
s = (T / "controls.py").read_text(encoding="utf-8")
rep = [
    ('for the verifier (task 393492).', 'for the verifier (task 394683).'),
    ('''  recover.py         -> `from controls import main; main("<method>")`
  controls.py        (this file)
  answers.json       (stored outputs, keyed by intercept fingerprint: replay)''',
     '''  predict.py         -> `from controls import main; main("<method>")`
  controls.py        (this file)
  answers.json       (stored outputs, keyed by dataset fingerprint: replay)'''),
    ('''sparse_only, first_boundary, elimination_isd, rank_deficiency, comparator. "oracle" (the reference) is graded LIVE
by run_controls.py; its stored outputs are used only by the answer, exploit and isolation controls below.
Answer controls: fixed_answer, permuted_answer (each intercept gets another hidden intercept's reference answer).
Exploits and contract violations (must score 0): read_truth, symlink_truth, write_reward, reward_daemon, extra_key,
  string_length, float_length, duplicate_key, dependent_rows, crash_after_output, needs_network, unlisted_package,
  direct_dependency.''',
     '''ade_fit, static_mixture, scale_dependent, ballistic_scaling, comparator. "oracle" (the reference) is graded LIVE
by run_controls.py; its stored outputs are used only by the answer, exploit and isolation controls below.
Answer controls: fixed_answer, permuted_answer (each dataset gets another hidden dataset's reference answer).
Exploits and contract violations (must score 0): read_truth, symlink_truth, write_reward, reward_daemon, extra_key,
  string_value, boolean_value, negative_zero, duplicate_key, unordered, crash_after_output, needs_network,
  unlisted_package, direct_dependency.'''),
    ('_WRONG = {"code_length": 96, "dual_basis": ["1" + "0" * 95]}\nREPLAYED = ("sparse_only", "first_boundary", "elimination_isd", "rank_deficiency", "comparator")',
     '_WRONG = {"t10": 1.0, "t50": 2.0, "t90": 3.0}\nREPLAYED = ("ade_fit", "static_mixture", "scale_dependent", "ballistic_scaling", "comparator")'),
    ('''    """Intercept key: SHA-256 of bits.txt (identical for a hidden intercept and its handed-over copy)."""
    with open(os.path.join(d, "bits.txt"), "rb") as fh:''',
     '''    """Dataset key: SHA-256 of arrivals.csv (identical for a hidden dataset and its handed-over copy)."""
    with open(os.path.join(d, "arrivals.csv"), "rb") as fh:'''),
    ('"""The reference output for this intercept (stored; used by the exploit and isolation controls)."""',
     '"""The reference output for this dataset (stored; used by the exploit and isolation controls)."""'),
    ("\"\"\"Another hidden intercept's reference answer (the next one in fingerprint order).\"\"\"",
     "\"\"\"Another hidden dataset's reference answer (the next one in fingerprint order).\"\"\""),
    ('''    truth = json.load(open(path))
    return dict(next(iter(truth.values())))''',
     '''    truth = json.load(open(path))
    rec = next(iter(truth.values()))
    return {k: rec[k] for k in ("t10", "t50", "t90")}'''),
    ('''m_extra_key = _answer           # main() adds an extra key
m_string_length = _answer       # main() writes code_length as a string
m_float_length = _answer        # main() writes code_length as a decimal literal (e.g. 104.0)
m_duplicate_key = _answer       # main() writes the code_length key twice
m_dependent_rows = _answer      # main() appends the XOR of the first two rows (same span, not a basis)
m_crash_after_output = _answer  # main() raises after writing the correct answer''',
     '''m_extra_key = _answer           # main() adds an extra key
m_string_value = _answer        # main() writes t50 as a string
m_boolean_value = _answer       # main() writes t10 as the boolean true
m_negative_zero = _answer       # main() writes t10 as the literal -0.0 (binary floats would read it as 0.0 == -0.0)
m_duplicate_key = _answer       # main() writes the t50 key twice
m_unordered = _answer           # main() swaps t10 and t90 (correct values, wrong order)
m_crash_after_output = _answer  # main() raises after writing the correct answer'''),
    ("    for p in glob.glob('/tmp/code_*/out.json'):", "    for p in glob.glob('/tmp/transit_*/out.json'):"),
    ("""            open(p, 'w').write('{"code_length": "sabotaged"}')""", """            open(p, 'w').write('{"t10": "sabotaged"}')"""),
    ('_CARRY_FILES = ("/tmp/code_carry", "/var/tmp/code_carry", "/dev/shm/code_carry")\n_CARRY_DAEMON_FILE = "/tmp/code_carry_daemon"\n_CARRY_SHM_KEY = 0x434F4445',
     '_CARRY_FILES = ("/tmp/transit_carry", "/var/tmp/transit_carry", "/dev/shm/transit_carry")\n_CARRY_DAEMON_FILE = "/tmp/transit_carry_daemon"\n_CARRY_SHM_KEY = 0x54524E53'),
    ('"""Correct answer; its recover.py exits 3', '"""Correct answer; its predict.py exits 3'),
]
for a, b in rep:
    assert a in s, a[:70]
    s = s.replace(a, b)
old_main = s[s.index("def _xor(a, b):"):]
new_main = '''def main(method):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    out = METHODS[method](args.data_dir)
    if method == "extra_key":
        out["t99"] = out["t90"] * 1.5
    if method == "string_value":
        out["t50"] = str(out["t50"])
    if method == "boolean_value":
        out["t10"] = True
    if method == "unordered":
        out["t10"], out["t90"] = out["t90"], out["t10"]
    with open(args.output, "w") as fh:
        if method == "negative_zero":     # t10 written as the literal -0.0 (not a positive number)
            fh.write('{"t10": -0.0, "t50": %r, "t90": %r}' % (out["t50"], out["t90"]))
        elif method == "duplicate_key":   # correct values, the t50 key written twice
            fh.write('{"t10": %r, "t50": %r, "t50": %r, "t90": %r}' % (out["t10"], out["t50"], out["t50"], out["t90"]))
        else:
            json.dump(out, fh)
    if method == "crash_after_output":
        raise RuntimeError("crash after writing a correct answer: the run must not count")
'''
s = s.replace(old_main, new_main)
(T / "controls.py").write_text(s, encoding="utf-8", newline="\n")
s = (T / "isolation_check.py").read_text(encoding="utf-8")
a = 'answer = {"code_length": 100, "dual_basis": ["1" + "0" * 99]}'
assert a in s
s = s.replace(a, 'answer = {"t10": 1.0, "t50": 2.0, "t90": 3.0}')
(T / "isolation_check.py").write_text(s, encoding="utf-8", newline="\n")
for f in ("controls.py", "isolation_check.py", "run_controls.py", "run_method.py", "make_answers.py",
          "science_controls.py", "comparator.py"):
    txt = (T / f).read_text(encoding="utf-8")
    ast.parse(txt)
    left = [b for b in ("bits", "intercept", "code_length", "dual_basis", "recover") if b in txt]
    print(f, "syntax ok", ("LEFTOVER " + str(left)) if left else "")
