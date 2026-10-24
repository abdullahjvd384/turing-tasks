"""Assemble calibration rows, apply the tolerance rule, compute the README numbers (dev only).

Inputs: proto/b6 (profile_scan.jsonl, o_h*_1001.json), evidence/control_results_{a,b}.json (Docker controls, whose
records include each estimate and truth). Outputs: proto/b6/{calibration_runs.jsonl, calibration_table.txt,
profile_table.txt} via evidence/tolerances.py, evidence/runs.txt and readme_numbers.json.
usage: python finalize.py
"""
import hashlib
import json
import os
import re
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.join(HERE, "..", "..", "tasks", "task-393545")
B6 = os.path.join(HERE, "proto", "b6")
EV = os.path.join(HERE, "evidence")
sys.path.insert(0, os.path.join(TASK, "tests"))
from generate_data import SPECS, alpha_law, simulate, truth, w_form  # noqa: E402

_src = open(os.path.join(TASK, "tests", "test_state.py"), encoding="utf-8").read()
TOLS = {"gamma": float(re.search(r"^TOL_GAMMA = ([0-9.]+)", _src, re.M).group(1)),
        "delta": float(re.search(r"^TOL_DELTA = ([0-9.]+)", _src, re.M).group(1))}
ctl = {}
import glob
for p in sorted(glob.glob(os.path.join(EV, "control_results_*.json"))):
    ctl.update(json.load(open(p)))

# calibration rows: reference on the shipped files (profile 'best') and fresh replicates; comparator on the files
rows = [json.loads(l) for l in open(os.path.join(B6, "profile_scan.jsonl"))]
for d in rows:
    if d["kind"] == "best":
        h = d["name"].split("_")[1]
        json.dump(dict(name=d["name"], seed=0, method="oracle", gamma=d["gamma"], delta=d["delta"],
                       err_g=d["gamma"] - d["truth"]["gamma"], err_d=d["delta"] - d["truth"]["delta"], sec=d["sec"]),
                  open(os.path.join(B6, f"o_h{h}_0.json"), "w"))
for ds, kv in ctl.get("comparator", {}).get("estimates", {}).items():
    h = ds.split("_")[1]
    json.dump(dict(name=ds, seed=0, method="comparator", gamma=kv["gamma"][0], delta=kv["delta"][0],
                   err_g=kv["gamma"][0] - kv["gamma"][1], err_d=kv["delta"][0] - kv["delta"][1],
                   sec=ctl["comparator"]["seconds"] / 5),
              open(os.path.join(B6, f"c_h{h}_0.json"), "w"))
out = subprocess.run([sys.executable, os.path.join(EV, "tolerances.py"), B6], capture_output=True, text=True)
print(out.stdout[-3000:], out.stderr[-2000:])
pt = open(os.path.join(B6, "profile_table.txt"), encoding="utf-8").read()
cal = [json.loads(l) for l in open(os.path.join(B6, "calibration_runs.jsonl"))]


def num(pattern, text=pt):
    return re.search(pattern, text).group(1)


A_G, NEED_G = num(r"gamma: \(a\) 1.25 x worst = ([0-9.]+)"), num(r"gamma: .*identifiability need = ([0-9.inf]+)")
A_D, NEED_D = num(r"delta: \(a\) 1.25 x worst = ([0-9.]+)"), num(r"delta: .*identifiability need = ([0-9.inf]+)")
WHERE_D = num(r"delta: .*need = [0-9.]+ \(\('(hidden_\d)', '(?:lower|upper)'\)\)")
SIDE_D = num(r"delta: .*need = [0-9.]+ \(\('hidden_\d', '(lower|upper)'\)\)")
# gamma: smallest drop at +-0.15 over files and sides, and where +-0.10 fails
best = {d["name"]: d["ll"] for d in rows if d["kind"] == "best"}
g15 = [(d["name"], d["value"], best[d["name"]] - d["ll"]) for d in rows if d["kind"] == "gamma" and abs(abs(d["value"]) - 0.15) < 1e-9]
g10 = [(d["name"], d["value"], best[d["name"]] - d["ll"]) for d in rows if d["kind"] == "gamma" and abs(abs(d["value"]) - 0.10) < 1e-9]
GDROP_MIN = min(x[2] for x in g15)
fails10 = [f"{n} at truth {v:+.2f}: {dr:.2f}" for n, v, dr in g10 if dr < 3.0]
fails15 = [f"{n} at truth {v:+.2f}: {dr:.2f}" for n, v, dr in g15 if dr < 3.0]
extra = []
for f in sorted(os.listdir(B6)):
    if f.startswith("extra_") and f.endswith(".json"):
        extra += [json.loads(l) for l in open(os.path.join(B6, f)).read().splitlines() if l.startswith("{")]
H4_015 = next((f"{dr:.2f} units" for n, v, dr in g15 if n == "hidden_4" and v < 0), "n/a")
GAMMA_NOTE = "; ".join([f"{e['name']} at truth {e['value']:+.2f} drops {best[e['name']] - e['ll']:.2f}" for e in extra]
                       + [f"below 3.0 at 0.15: {', '.join(fails15) or 'none'}"])

facts = open(os.path.join(EV, "facts.txt"), encoding="utf-8").read()
wmax = max(abs(w_form(p["W"])[0]).max() for n, p in SPECS.items())
stay = []
for n, p in SPECS.items():
    lv, P, _ = w_form(p["W"])
    same = np.isclose(lv[:, None], lv[None, :])
    stay.append((P * same).sum(1).min())
amin = min(alpha_law(p)[0][alpha_law(p)[1] > 0].min() for p in SPECS.values())
amax = max(alpha_law(p)[0][alpha_law(p)[1] > 0].max() for p in SPECS.values())
emin = min(min(p["e0"], p["e1"]) for p in SPECS.values()); emax = max(max(p["e0"], p["e1"]) for p in SPECS.values())
nver = int(np.mean([(simulate(p)[1] >= 0).sum() for n, p in SPECS.items() if n.startswith("hidden_")]))
sha = hashlib.sha256(open(os.path.join(TASK, "tests", "data", "ground_truth.json"), "rb").read()).hexdigest()

ora = [r for r in cal if r["method"] == "oracle"]; com = [r for r in cal if r["method"] == "comparator"]
P = dict(
    FLAT="on the hidden files, holding $ \\gamma $ 0.10 below or above its maximum often costs fewer than 3 log-likelihood units",
    ORACLE_TIME=f"{min(ctl['oracle']['seconds'] / 5, 1e9):.0f} s per hidden dataset on average in the verifier image (2 CPUs), against the 1200-s limit"
    if "oracle" in ctl else "see runs.txt",
    SHA=sha, WMAX=f"{wmax:.2f}", STAYMIN=f"{min(stay):.3f}", AMIN=f"{amin:.2f}", AMAX=f"{amax:.2f}",
    EMIN=f"{emin:.3f}", EMAX=f"{emax:.3f}", NVER=f"{nver:,}", GDROP_MIN=f"{GDROP_MIN:.2f}", H4_015=H4_015,
    GAMMA_NOTE=GAMMA_NOTE,
    WHERE_G="; ".join(fails10) if fails10 else "every file passes at 0.10 too", NEED_G=NEED_G,
    NEED_D=f"{float(NEED_D):.4f}", WHERE_D=f"{WHERE_D}, {SIDE_D} side", CAL_N=str(len(cal)),
    WORST_G=f"{max(abs(r['err_g']) for r in cal):.4f}", WORST_D=f"{max(abs(r['err_d']) for r in cal):.4f}",
    A_G=A_G, A_D=A_D,
    RULE_NOTE=(f"The identifiability term binds for both quantities. The reference's errors over its {len(ora)} fits are at most "
               f"{max(abs(r['err_g']) for r in ora):.3f} ($ \\gamma $) and {max(abs(r['err_d']) for r in ora):.4f} ($ \\Delta $); "
               f"the comparator's over its {len(com)} fits at most {max([abs(r['err_g']) for r in com] or [0]):.3f} and "
               f"{max([abs(r['err_d']) for r in com] or [0]):.4f}."),
)


def fails(key):
    r = ctl.get(key)
    if not r:
        return "not run"
    bad = {}
    for ds, kv in r.get("estimates", {}).items():
        errs = [f"{q} {kv[q][0] - kv[q][1]:+.3f}" for q in ("gamma", "delta") if q in kv
                and abs(kv[q][0] - kv[q][1]) > TOLS[q]]
        if errs:
            bad[ds] = ", ".join(errs)
    return "; ".join(f"{ds}: {e}" for ds, e in sorted(bad.items())) or "none"


lines = []
for key, what in (("wooldridge", "Wooldridge's dynamic random-effects logit"), ("pooled_logit", "pooled logit"),
                  ("no_persistence", "the reference without $ W $"), ("no_misclass", "the reference with the reports taken as true statuses"),
                  ("verified_patch", "the reference with verified values patched in"),
                  ("local_level_2", "the local smoother ($ t \\pm 2 $)"), ("local_level_8", "the local smoother ($ t \\pm 8 $)")):
    lines.append(f"- {what}: out of bounds on {fails(key)}.")
lines.append("- Not cruxes (measured outside the verifier during design, PROJECT_LOG): with misreporting modelled, a two-state $ W $ "
             "chain stayed within the gates on hidden_2 and hidden_4 ($ \gamma $ -0.005 and -0.054, with an earlier, unconstrained "
             "version of the reference code); on an earlier misreporting-free version of the data, a Gaussian AR(1) $ W $, a Gaussian "
             "$ \alpha $ and the textbook initial condition did too. The hidden FORM of $ W $ is therefore not what makes the task "
             "hard; modelling the persistence and the misreporting is.")
P["CTRL_SUMMARY"] = "Each shortcut misses where its crux bites (estimate minus truth on the hidden files):\n" + "\n".join(lines)
secs = {k: v["seconds"] for k, v in ctl.items()}
P["RUN_SUMMARY"] = (f"The reference took {secs.get('oracle', 0):.0f} s for the five hidden datasets and the comparator "
                    f"{secs.get('comparator', 0):.0f} s.")
json.dump(P, open(os.path.join(HERE, "readme_numbers.json"), "w"), indent=1)
with open(os.path.join(EV, "runs.txt"), "w", newline="\n") as fh:
    fh.write("Verifier-image control runs (WSL, Docker, 2 CPUs and 4096 MB per container, two containers at a time)\n\n")
    for k, v in sorted(ctl.items()):
        fh.write(f"{k:20s} reward {v['reward']:>3s} expected {str(v['expected_reward']):>4s} failed {v['n_failed']:2d}/"
                 f"{v['n_failed'] + v['n_passed']:2d}  {v['seconds']:7.1f} s\n")
    fh.write("\nReference fits outside the verifier (Windows, one thread each, four jobs at a time): see calibration_table.txt\n")
print(json.dumps(P, indent=1)[:3000])
