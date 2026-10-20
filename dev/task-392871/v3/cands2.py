import json, sys, importlib.util
from pathlib import Path
s = importlib.util.spec_from_file_location("gen", Path(__file__).resolve().parent / "gen_v3.py"); G = importlib.util.module_from_spec(s); s.loader.exec_module(G)
C = {
 "i": {"hidden_4": dict(SO=18), "hidden_5": dict(delay_owner=[(1, G.QUICK), (4, G.SLUGGISH)])},
 "ii": {"hidden_4": dict(SO=20, delay_owner=[(1, G.QUICK), (3, G.SLOW)]), "hidden_5": dict(delay_owner=[(1, G.QUICK), (3, G.SLOW), (6, G.SLUGGISH)])},
}
print(json.dumps(C[sys.argv[1]]))
