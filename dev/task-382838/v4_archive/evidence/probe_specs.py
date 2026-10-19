"""Probe candidate exposure factors for hidden_1/2/4/5 on their real seeds: reference, smooth profile
and free three-day table errors (no files written to the task)."""
import copy, importlib.util, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "dev/task-382838/provenance"))
import generate_data as G
spec = importlib.util.spec_from_file_location("oracle_core", ROOT / "tasks/task-382838/solution/estimate.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); sys.modules["oracle_core"] = m
import controls as C
CAND = {"hidden_1": dict(intake=[1.5], dispatch=[8.0]), "hidden_2": dict(intake=[0.4], dispatch=[6.0]),
        "hidden_4": dict(dispatch=[8.0]), "hidden_5": dict(intake=[0.5], dispatch=[6.0])}
for name in sys.argv[1:] or CAND:
    s = copy.deepcopy(G.SPECS[name]); s["exposure"] = CAND[name]
    t = G.truth(s)
    with tempfile.TemporaryDirectory() as td:
        G.write_dataset(Path(td), s, s["seed"])
        out = []
        for k in ("smooth_profile", "three_positions"):
            med, q = C.METHODS[k](td); out.append(f"{k} {med - t['median']:+.3f}/{q - t['q95']:+.3f}")
        med, q = C._reference(td); out.append(f"oracle {med - t['median']:+.3f}/{q - t['q95']:+.3f}")
    print(name, CAND[name], " | ".join(out), flush=True)
