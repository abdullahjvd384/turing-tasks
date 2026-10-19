"""Finite-sample check of candidate specifications for one hidden file: build a temporary task directory (the real
solution, one regenerated hidden file) and run dev/shared/profile_quantiles.py on it.
usage: python cand_profile.py <label> <hidden_k> '<json overrides>' <tol_median> <tol_q95>"""
import copy, json, shutil, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "provenance"))
import generate_data as G  # noqa: E402

label, name, over, tm, tq = sys.argv[1], sys.argv[2], json.loads(sys.argv[3]), sys.argv[4], sys.argv[5]
spec = copy.deepcopy(G.SPECS[name])
for k, v in over.items():
    spec[k] = tuple(v) if k == "washdown" else (G.__dict__[v] if isinstance(v, str) and v.isupper() else v)
work = Path(tempfile.mkdtemp(prefix=f"cand_{label}_", dir=ROOT / "dev" / "task-382838" / ".tmp"))
(work / "solution").mkdir(); (work / "tests" / "data").mkdir(parents=True)
shutil.copy(ROOT / "tasks" / "task-382838" / "solution" / "estimate.py", work / "solution" / "estimate.py")
G.write_dataset(work / "tests" / "data" / name, spec, spec["seed"], prefix="hidden_")
(work / "tests" / "data" / "ground_truth.json").write_text(json.dumps({name: G.truth(spec)}))
r = subprocess.run([sys.executable, str(ROOT / "dev" / "shared" / "profile_quantiles.py"), str(work), tm, tq, name],
                   capture_output=True, text=True)
print(f"== {label}: {json.dumps(over)}")
print("\n".join(l for l in r.stdout.splitlines() if "pinned" in l or "free fit" in l or "FILES" in l), flush=True)
