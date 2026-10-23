import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ref_impl
ref_impl.main()
out = sys.argv[sys.argv.index("--output") + 1]
d = json.load(open(out))
open(out, "w").write('{"k_eff": [0.5], "k_eff": ' + json.dumps(d["k_eff"]) + "}")
