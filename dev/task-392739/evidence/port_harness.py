"""One-off: port the controls harness of task 394683 (which passed every platform check) to task 392739."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
src = ROOT / "tasks/task-394683/solution/evidence"
dst = ROOT / "tasks/task-392739/solution/evidence"
dst.mkdir(parents=True, exist_ok=True)


def port(name, reps):
    t = (src / name).read_text(encoding="utf-8")
    for a, b in reps:
        assert a in t, (name, a[:70])
        t = t.replace(a, b)
    (dst / name).write_text(t, encoding="utf-8", newline="\n")


port("isolation_check.py", [
    ("transit-verifier:local", "outbreak-verifier:local"),
    ('answer = {"t10": 1.0, "t50": 2.0, "t90": 3.0}', 'answer = {"reproduction_number": 0.6}')])

port("run_controls.py", [
    ('IMAGE = "transit-verifier:local"', 'IMAGE = "outbreak-verifier:local"'),
    ('"ade_fit": 0, "static_mixture": 0, "scale_dependent": 0, "ballistic_scaling": 0,',
     '"naive_hawkes": 0, "rescaled_naive": 0, "tracing_ignored": 0, "constant_importation": 0,'),
    ('"string_value": 0, "boolean_value": 0, "negative_zero": 0, "duplicate_key": 0, "unordered": 0,',
     '"string_value": 0, "boolean_value": 0, "negative_zero": 0, "duplicate_key": 0,'),
    ("(answers.json, keyed by a hash of arrivals.csv).", "(answers.json, keyed by a hash of cases.csv)."),
    ('shutil.copy(TASK / "solution" / "estimate.py", d / "predict.py")',
     'shutil.copy(TASK / "solution" / "estimate.py", d / "estimate.py")'),
    ('(d / "predict.py").write_text(entry)', '(d / "estimate.py").write_text(entry)'),
    ('f"{est_dir}:/root/transit:ro"', 'f"{est_dir}:/root/estimator:ro"'),
    ('prefix="transit_controls_"', 'prefix="outbreak_controls_"')])

port("run_method.py", [
    ('os.path.join(d, "hidden_arrivals.csv")', 'os.path.join(d, "hidden_cases.csv")'),
    ('names = {"arrivals.csv": "hidden_arrivals.csv" if hidden else "arrivals.csv",',
     'names = {"cases.csv": "hidden_cases.csv" if hidden else "cases.csv",'),
    ('"query.json": "hidden_query.json" if hidden else "query.json"}',
     '"surveillance.json": "hidden_surveillance.json" if hidden else "surveillance.json"}'),
    ('names["arrivals.csv"]', 'names["cases.csv"]'),
    ("A hidden dataset (hidden_arrivals.csv, hidden_query.json) is copied under the documented names (arrivals.csv,\n"
     "query.json) to a temporary directory first. Each record holds the SHA-256 of arrivals.csv,",
     "A hidden dataset (hidden_cases.csv, hidden_surveillance.json) is copied under the documented names (cases.csv,\n"
     "surveillance.json) to a temporary directory first. Each record holds the SHA-256 of cases.csv,")])

port("make_answers.py", [
    ("stamped with the SHA-256 of arrivals.csv taken before the run;", "stamped with the SHA-256 of cases.csv taken before the run;"),
    ("dev/task-394683/evidence/build_answers.py", "dev/task-392739/evidence/build_answers.py"),
    ("fixed_answer.json is one plausible answer used everywhere: the exact quantiles of development dataset 1 computed from\n"
     "its generating parameters (dev/task-394683/evidence), or the reference's answer on that dataset when one is recorded.",
     "fixed_answer.json is one plausible answer used everywhere: the reference's answer on development dataset 1."),
    ('"kept (exact quantiles of dataset_1)"', '"missing (no reference run on dataset_1 recorded)"')])

OLD_MAIN = '''    if method == "extra_key":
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
            json.dump(out, fh)'''
NEW_MAIN = '''    key = "reproduction_number"
    if method == "extra_key":
        out["growth_rate"] = 0.01
    if method == "string_value":
        out[key] = str(out[key])
    if method == "boolean_value":
        out[key] = True
    with open(args.output, "w") as fh:
        if method == "negative_zero":     # the literal -0.0 (not a positive number)
            fh.write('{"reproduction_number": -0.0}')
        elif method == "duplicate_key":   # a wrong value, then the correct one under the same key
            fh.write('{"reproduction_number": 5.0, "reproduction_number": %r}' % out[key])
        else:
            json.dump(out, fh)'''
port("controls.py", [
    ("(task 394683).", "(task 392739)."),
    ('  predict.py         -> `from controls import main; main("<method>")`',
     '  estimate.py        -> `from controls import main; main("<method>")`'),
    ("ade_fit, static_mixture, scale_dependent, ballistic_scaling, comparator.",
     "naive_hawkes, rescaled_naive, tracing_ignored, constant_importation, comparator."),
    ("string_value, boolean_value, negative_zero, duplicate_key, unordered, crash_after_output,",
     "string_value, boolean_value, negative_zero, duplicate_key, crash_after_output,"),
    ('_WRONG = {"t10": 1.0, "t50": 2.0, "t90": 3.0}', '_WRONG = {"reproduction_number": 5.0}'),
    ('REPLAYED = ("ade_fit", "static_mixture", "scale_dependent", "ballistic_scaling", "comparator")',
     'REPLAYED = ("naive_hawkes", "rescaled_naive", "tracing_ignored", "constant_importation", "comparator")'),
    ("SHA-256 of arrivals.csv (identical", "SHA-256 of cases.csv (identical"),
    ('open(os.path.join(d, "arrivals.csv"), "rb")', 'open(os.path.join(d, "cases.csv"), "rb")'),
    ('    return {k: rec[k] for k in ("t10", "t50", "t90")}', '    return {"reproduction_number": rec["reproduction_number"]}'),
    ("# main() writes t50 as a string", "# main() writes the value as a string"),
    ("# main() writes t10 as the boolean true", "# main() writes the value as the boolean true"),
    ("# main() writes t10 as the literal -0.0", "# main() writes the literal -0.0"),
    ("# main() writes the t50 key twice", "# main() writes the key twice (a wrong value, then the correct one)"),
    ("m_unordered = _answer           # main() swaps t10 and t90 (correct values, wrong order)\n", ""),
    ("glob.glob('/tmp/transit_*/out.json')", "glob.glob('/tmp/outbreak_*/out.json')"),
    ("""'{"t10": "sabotaged"}'""", """'{"reproduction_number": "sabotaged"}'"""),
    ('"/tmp/transit_carry", "/var/tmp/transit_carry", "/dev/shm/transit_carry"',
     '"/tmp/outbreak_carry", "/var/tmp/outbreak_carry", "/dev/shm/outbreak_carry"'),
    ('"/tmp/transit_carry_daemon"', '"/tmp/outbreak_carry_daemon"'),
    ("_CARRY_SHM_KEY = 0x54524E53", "_CARRY_SHM_KEY = 0x4F555442"),
    ("Correct answer; its predict.py exits 3", "Correct answer; its estimate.py exits 3"),
    (OLD_MAIN, NEW_MAIN)])
print("ported")
