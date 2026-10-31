"""Fill the {{...}} placeholders of tasks/task-393474/README.md from the result files (no number typed by hand).
Sources: main*.jsonl.w* (fits), tolerances.json and calibration_table.txt (calibrate_table.py), control_results.json
(run_controls.py in the verifier image), logs/final (final_validation.sh).  usage: python fill_readme.py"""
import glob
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[2] / "tasks" / "task-393474"
TOL = json.loads((HERE / "tolerances.json").read_text())
rows = [json.loads(l) for f in sorted(glob.glob(str(HERE / "main*.jsonl.w*"))) for l in open(f) if l.strip()]
ship = {}
for r in rows:
    if "/shipped/hidden_" in r["data"]:
        ship.setdefault(r["tag"], {})[r["data"].rsplit("/", 1)[1]] = r


def pct(x):
    return f"{100 * x:+.0f} %"


def rng(vals, f=pct):
    return f"{f(min(vals))} to {f(max(vals))}"


def margin(r):
    return max(r["maxA"] / TOL["A"], abs(r["drho"]) / TOL["rho"], r["maxf"] / TOL["f"], abs(r["relV"]) / TOL["V"])


def margins(tag):
    m = [margin(r) for r in ship[tag].values()]
    assert len(m) == 6, (tag, len(m))
    return f"worst check {min(m):.1f} to {max(m):.1f} times its tolerance"


fill = {}
p = ship["plain"]
fill["PLAIN_VRANGE"] = f"{min(r['V'] for r in p.values()):.2f} to {max(r['V'] for r in p.values()):.2f}"
fill["PLAIN_REL"] = rng([r["relV"] for r in p.values()])
fill["WARM_REL"] = "relative error " + rng([r["relV"] for r in ship["warmstart"].values()]) + " on every file"
fill["NOCM"] = margins("nocm")
fill["NOLEVEL"] = margins("nolevel")
sm = [margin(r) for t in ("smoother_s1p5", "smoother_s3", "smoother_s15") for r in ship[t].values()]
fill["SMOOTH"] = f"worst check {min(sm):.1f} to {max(sm):.1f} times its tolerance, variance " + \
    rng([r["relV"] for t in ("smoother_s1p5", "smoother_s3", "smoother_s15") for r in ship[t].values()])
ref = [r for r in rows if r["tag"] in ("ref", "ref_k2", "ref_k3") and "hidden" in r["data"]]
fill["REF_VRANGE"] = rng([r["relV"] for r in ref]) + f" over {len(ref)} fits"
edges = sorted((r for r in rows if r["tag"] == "ref_edge"), key=lambda r: r["data"])
fill["EDGE"] = ", ".join(f"{r['data'].rsplit('/', 1)[1]} {pct(r['relV'])}" for r in edges) + \
    f" (variance, relative); matrix at most {max(r['maxA'] for r in edges):.3f}, fractions at most " \
    f"{max(r['maxf'] for r in edges):.3f}"
cal = (TASK / "solution" / "evidence" / "calibration_table.txt").read_text().splitlines()
worst = [l for l in cal if l.startswith("worst ")]
nfit = [l for l in cal if l.endswith(" fits") and l.split()[0].isdigit()][0].split()[0]
fill["TOL_RULE"] = (f"`TOL_A = {TOL['A']:.3f}`, `TOL_RHO = {TOL['rho']:.3f}`, `TOL_F = {TOL['f']:.3f}` (absolute), "
                    f"`TOL_V = {TOL['V']:.3f}` (relative). Rule: the smallest multiple of 0.005 at least 1.25 times the "
                    f"worst error of the correct methods over {nfit} fits: the reference on the six shipped hidden files "
                    "and three fresh realisations of each hidden specification (seed + 1000 k), and the two correct "
                    "alternatives (below) on the shipped files and one fresh realisation each. "
                    + " ".join(w.replace("worst ", "Worst ", 1) + "." for w in worst)
                    + " (`solution/evidence/calibration_table.txt`).")
fill["VALIDATION"] = (HERE / "validation_paragraph.txt").read_text().strip()
res = json.loads((HERE / "control_results.json").read_text())
DESC = json.loads((HERE / "control_descriptions.json").read_text())
det = json.loads((HERE / "determinism_summary.json").read_text())    # written by summarize_final.py
fill["REF_TIME"] = (f"In the verifier image (2 CPUs) a run of six hidden datasets took {min(det['run_secs'])} to "
                    f"{max(det['run_secs'])} s including probes and cleanup, with up to three runs sharing the laptop "
                    f"(about {max(det['run_secs']) / 6:.0f} s per dataset at most; limit 600 s per dataset).")
lines = ["| Control | What it does | Expected | Reward | Failed checks |", "|---|---|---|---|---|"]
res["oracle"] = dict(expected_reward=1, reward=det["reward"], n_failed=det["n_failed"], n_passed=det["n_passed"],
                     as_expected=det["reward"] == "1")
for name, d in DESC.items():
    r = res[name]
    total = r["n_failed"] + r["n_passed"]
    lines.append(f"| `{name}` | {d} | {r['expected_reward']} | {r['reward']} | {r['n_failed']} of {total} |")
fill["CONTROLS_TABLE"] = "\n".join(lines)
bad = [n for n in DESC if not res[n]["as_expected"]]
assert not bad, f"controls not as expected: {bad}"
hb = [margin(r) for r in ship["hourblocks"].values()]
fill["CONTROLS_SUMMARY"] = (
    "Two correct methods that differ from the oracle score 1: the structurally independent comparator and "
    "`exact_variant`. Every control that omits the salience or the co-evoked crux, or the level, scores 0 and fails on "
    "all six files (worst check per file over its tolerance, `solution/evidence/control_margins.txt`: `plain` "
    f"{min(margin(r) for r in ship['plain'].values()):.1f} to {max(margin(r) for r in ship['plain'].values()):.1f}, "
    f"`warmstart` {min(margin(r) for r in ship['warmstart'].values()):.1f} to "
    f"{max(margin(r) for r in ship['warmstart'].values()):.1f}, `nolevel` "
    f"{min(margin(r) for r in ship['nolevel'].values()):.1f} to {max(margin(r) for r in ship['nolevel'].values()):.1f}, "
    "`nocm` and the smoothers above 10). Open risk, stated plainly: `hourblocks` (a free hourly level, otherwise the "
    f"reference) fails only hidden_5, by {max(hb):.2f} times the spectral-radius bound, and passes the other five "
    f"files ({sorted(hb)[0]:.2f} to {sorted(hb)[-2]:.2f}); the level is therefore a weak crux in this task, and the "
    "difficulty rests on the salience and the co-evoked clusters.")
s = (TASK / "README.md").read_text(encoding="utf-8")
for k, v in fill.items():
    s = s.replace("{{" + k + "}}", v)
left = re.findall(r"\{\{[A-Z_]+\}\}", s)
(TASK / "README.md").write_text(s, encoding="utf-8", newline="\n")
print("filled", sorted(fill), "left:", left)
