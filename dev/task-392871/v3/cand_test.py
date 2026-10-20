"""Generate a candidate hidden file (real seed, spec overrides) and run traps + profile on it."""
import json, sys, subprocess, importlib.util
from pathlib import Path
HERE = Path(__file__).resolve().parent
s = importlib.util.spec_from_file_location("gen", HERE / "gen_v3.py"); G = importlib.util.module_from_spec(s); s.loader.exec_module(G)
tag, f, over = sys.argv[1], sys.argv[2], eval(sys.argv[3], vars(G))
spec = dict(G.SPECS[f]); spec.update(over)
root = HERE / "cands" / tag
G.write_dataset(root / "hidden" / f, spec, spec["seed"], prefix="hidden_")
(root / "hidden" / "ground_truth.json").write_text(json.dumps({f: G.truth(spec)}))
print(tag, f, over, flush=True)
subprocess.run([sys.executable, "probe.py", str(root), "ref,no_inspection,owner_one_pmf,start_min,v2like", f, "1"], cwd=HERE)
subprocess.run([sys.executable, "profile_v3.py", "estimate.py", str(root / "hidden"), str(root / "hidden" / "ground_truth.json"), "0.30", "0.50", f], cwd=HERE)
