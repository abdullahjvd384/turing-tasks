import json, sys
import importlib.util
from pathlib import Path
s = importlib.util.spec_from_file_location("gen", Path(__file__).resolve().parent / "gen_v3.py"); G = importlib.util.module_from_spec(s); s.loader.exec_module(G)
C = {
 "A": {"hidden_2": dict(delay_owner=[(1, G.QUICK), (4, G.SLUGGISH)]), "hidden_6": dict(delay_owner=[(1, G.QUICK), (4, G.SLUGGISH)])},
 "B": {"hidden_2": dict(delay_owner=[(1, G.QUICK), (3, G.SLOW), (6, G.SLUGGISH)], SO=20), "hidden_6": dict(delay_owner=[(1, G.QUICK), (3, G.LATE)], delay_net=G.SLOW)},
}
print(json.dumps(C[sys.argv[1]]))
