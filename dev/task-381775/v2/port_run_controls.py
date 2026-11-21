from pathlib import Path
s = Path("tasks/task-392762/solution/evidence/run_controls.py").read_text(encoding="utf-8")
def rep(a, b, n=1):
    global s
    assert s.count(a) == n, (a[:80], s.count(a))
    s = s.replace(a, b)
i0 = s.index("The two correct alternatives run LIVE"); i1 = s.index("usage: python run_controls.py")
s = s[:i0] + '''The two correct alternatives run LIVE in the verifier, exactly like a submission (never by replay):
  independent   grid_comparator.py (exact grid Gibbs for the latent action times, log-normal jump laws of the level
                factors, 18-bin duration histogram, 400 sweeps)
  fine_variant  fine_variant.py (the reference with 30-s, 61-point level factors, 15 proposals, 1500 sweeps)
Each is self-contained: its estimator directory holds only that file, installed as estimate.py. The negative
science controls are graded by replay of estimates computed once outside the verifier (controls.py,
replay_answers.json).

''' + s[i1:]
rep('''"""Grade every control of task 392762 (anticipated-block-reflexivity)''', '''"""Grade every control of task 381775 (remediation-audit-cascades)''')
rep('''  env VERIFIER_IMAGE  image (default anticip392762-verifier:local)''', '''  env VERIFIER_IMAGE  image (default remed381775-verifier:local)''')
rep('''      CONTROLS_LOGS   where each graded control's diagnostics.json, ctrf.json and pytest output are kept''',
    '''      CONTROLS_LOGS   where each graded control's diagnostics.json, run_times.json, ctrf.json and pytest output are kept''')
rep('''IMAGE = os.environ.get("VERIFIER_IMAGE", "anticip392762-verifier:local")
LIVE_ALTERNATIVES = {"alt_ar": "ar", "alt_mmpp": "mmpp"}
REPLAY = ("none", "bursts", "nocomp", "nolevel", "noinherit", "v393492", "smoother_s3", "smoother_s15")''',
'''IMAGE = os.environ.get("VERIFIER_IMAGE", "remed381775-verifier:local")
LIVE_ALTERNATIVES = {"independent": "grid_comparator.py", "fine_variant": "fine_variant.py"}
REPLAY = ("naive", "iid_delay", "busy_start", "nolevel", "smoother_5", "smoother_15", "smoother_45")''')
rep('''POSITIVE = ("oracle", "alt_ar", "alt_mmpp", "lingering_process",''', '''POSITIVE = ("oracle", "independent", "fine_variant", "lingering_process",''')
i0 = s.index("    if name in LIVE_ALTERNATIVES:"); i1 = s.index('    shutil.copy(TASK / "solution" / "estimate.py", d / "oracle_core.py")')
s = s[:i0] + '''    if name in LIVE_ALTERNATIVES:
        shutil.copy(TASK / "solution" / "evidence" / LIVE_ALTERNATIVES[name], d / "estimate.py")
        return d
''' + s[i1:]
rep('''    cid = f"anticctl-{name.replace('_', '-')}-{uuid.uuid4().hex[:8]}"''', '''    cid = f"remedctl-{name.replace('_', '-')}-{uuid.uuid4().hex[:8]}"''')
rep('''        for f in ("diagnostics.json", "ctrf.json", "pytest_stdout.txt"):
            if (logs / f).exists():
                shutil.copy(logs / f, keep / f)
''', '''        for f in ("diagnostics.json", "run_times.json", "ctrf.json", "pytest_stdout.txt"):
            if (logs / f).exists():
                shutil.copy(logs / f, keep / f)
        if (logs / "run_times.json").exists():
            r["run_seconds"] = json.loads((logs / "run_times.json").read_text()).get("seconds")
''')
rep('''    root = Path(tempfile.mkdtemp(prefix="anticip_controls_", dir=os.environ.get("CONTROLS_TMP")))''',
    '''    root = Path(tempfile.mkdtemp(prefix="remed_controls_", dir=os.environ.get("CONTROLS_TMP")))''')
for bad in ("anticip", "392762", "alt_ar", "alternatives.py", "trades"):
    if bad in s:
        print("left:", bad, [l for l in s.splitlines() if bad in l][:3])
Path("dev/task-381775/evidence/run_controls.py").write_text(s, encoding="utf-8", newline="\n")
print("ok")
