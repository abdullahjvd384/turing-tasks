import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ref_impl
ref_impl.main()
out = sys.argv[sys.argv.index("--output") + 1]
d = json.load(open(out))
json.dump({"k_eff": [repr(v) for v in d["k_eff"]]}, open(out, "w"))
