"""Trial 3 (2026-11-11): the v1.1.0 hidden specs 2, 4, 5 with moderately fast levels (tau 2400-3000 s).
usage: python gen_mod.py OUT_DIR NAME OFFSET   (NAME in M2 M4 M5)"""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("gd", ROOT / "tasks" / "task-393448" / "tests" / "generate_data.py")
gd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gd)
MOD = {"M2": ("hidden/dataset_2", dict(form="logou", sd=.80, tau=2400)),
       "M4": ("hidden/dataset_4", dict(form="jump", sd=.78, tau=2400)),
       "M5": ("hidden/dataset_5", dict(form="logou", sd=.78, tau=3000))}
if __name__ == "__main__":
    out, name, off = sys.argv[1], sys.argv[2], int(sys.argv[3])
    base, lev = MOD[name]
    sp = dict(gd.SPECS[base]); sp["level"] = lev; sp["seed"] = sp["seed"] + 60000
    gd.SPECS = {name: sp}
    r = gd.run_one(name, out, off)
    print(name, r["n_calls"], r["n_seet"], [round(v, 3) for v in r["response_fraction"]], round(r["alarm_share"], 4))
