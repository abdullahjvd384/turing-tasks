"""Hardening trial (2026-11-10, after the pass5 FAIL: claude-opus-5-5 [low] scored 1).

Same generator (tests/generate_data.py); only the trial SPECS change: heavy-tailed response delays (c 9.6-15 s,
gamma 0.5-0.62) so that silence and dusk censor a large share of the delay law, and stronger flock levels (log-sd
0.75-0.8, fast jump/semi-Markov regimes at tau 1300-1500 s or slow log-OU at tau 6000-9000 s).

usage: python gen_hard.py OUT_DIR NAME OFFSET
"""
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("gd", ROOT / "tasks" / "task-393448" / "tests" / "generate_data.py")
gd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gd)

H = {k.split("/")[1].replace("dataset_", "h"): dict(v) for k, v in gd.SPECS.items() if k.startswith("hidden/")}
KERN = {"h1": ((12.0, 14.0, 10.4), (0.55, 0.50, 0.60)),
        "h2": ((14.0, 12.8, 15.0), (0.50, 0.58, 0.55)),
        "h3": ((13.6, 11.2, 12.0), (0.52, 0.50, 0.62)),
        "h4": ((10.4, 14.4, 12.8), (0.60, 0.52, 0.50)),
        "h5": ((15.0, 9.6, 13.2), (0.50, 0.62, 0.54)),
        "h6": ((12.4, 14.8, 11.6), (0.56, 0.50, 0.58))}
LEV = {"h1": dict(form="jump", sd=.78, tau=1300),
       "h2": dict(form="logou", sd=.80, tau=7200),
       "h3": dict(form="semimarkov", sd=.78, tau=1500),
       "h4": dict(form="jump", sd=.80, tau=1400),
       "h5": dict(form="logou", sd=.78, tau=9000),
       "h6": dict(form="semimarkov", sd=.80, tau=1400)}
SLOW = {"s1": ("h1", dict(form="jump", sd=.80, tau=6000)), "s3": ("h3", dict(form="semimarkov", sd=.78, tau=6000)),
        "s4": ("h4", dict(form="jump", sd=.78, tau=8000)), "s6": ("h6", dict(form="semimarkov", sd=.80, tau=7000))}
for k in H:
    H[k]["c"], H[k]["g"] = KERN[k]
    H[k]["level"] = LEV[k]
    H[k]["seed"] = H[k]["seed"] + 50000

for k, (base, lev) in SLOW.items():
    H[k] = dict(H[base]); H[k]["level"] = lev

LARGE = {"L1": ("s1", ((.50, .05, .10), (.05, .45, .05), (.10, .05, .45)), (.0062, .0060, .0064)),
         "L3": ("s3", ((.45, .10, .00), (.10, .50, .05), (.00, .10, .40)), (.0064, .0060, .0080)),
         "L4": ("s4", ((.40, .05, .10), (.05, .45, .00), (.10, .00, .50)), (.0066, .0064, .0062)),
         "L5": ("h5", ((.45, .10, .00), (.10, .40, .10), (.00, .10, .45)), (.0062, .0062, .0060)),
         "L6": ("s6", ((.45, .15, .00), (.00, .40, .15), (.15, .00, .45)), (.0060, .0060, .0060))}
for k, (base, A, m) in LARGE.items():
    H[k] = dict(H[base]); H[k]["A"] = A; H[k]["m"] = m

if __name__ == "__main__":
    out, name, off = sys.argv[1], sys.argv[2], int(sys.argv[3])
    gd.SPECS = {name: H[name]}
    r = gd.run_one(name, out, off, keep_cause=False)
    print(name, off, r["n_calls"], r["n_seet"], [round(v, 3) for v in r["response_fraction"]],
          round(r["alarm_share"], 4))
