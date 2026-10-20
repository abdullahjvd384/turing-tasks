"""Real-fit probe of a candidate latency shape for one hidden file: regenerate the file with the hidden spec (its own
seed) and the candidate latency, then run the named estimators (controls.METHODS, "oracle" = reference).
usage: python real_probe.py <label> <hidden_k> '<latency json>' <est,est,...> [seed]"""
import importlib.util, json, sys, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE.parent / "provenance"), str(HERE)]
import generate_data as G  # noqa: E402

label, name, lat, ests = sys.argv[1], sys.argv[2], json.loads(sys.argv[3]), sys.argv[4].split(",")
spec = dict(G.SPECS[name]); spec["latency"] = lat
import os
if os.environ.get("SPEC_OVER"):
    spec.update(json.loads(os.environ["SPEC_OVER"]))
seed = int(sys.argv[5]) if len(sys.argv) > 5 else spec["seed"]
m = importlib.util.spec_from_file_location("oracle_core", ROOT / "tasks/task-382838/solution/estimate.py")
O = importlib.util.module_from_spec(m); m.loader.exec_module(O); sys.modules["oracle_core"] = O
import controls as C  # noqa: E402
tr = G.truth(spec)
with tempfile.TemporaryDirectory() as td:
    n = G.write_dataset(Path(td), spec, seed)
    for est in ests:
        t0 = time.time()
        med, q = C._reference(td) if est == "oracle" else C.METHODS[est](td)
        print(json.dumps(dict(label=label, file=name, seed=seed, n=n, est=est, truth=tr,
                              err=[round(med - tr["median"], 3), round(q - tr["q95"], 3)],
                              sec=round(time.time() - t0))), flush=True)
