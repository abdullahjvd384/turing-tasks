"""Fill the remaining v2 README placeholders (CRUX_TEXT, RUNS_TEXT, REGEN_TEXT) from the control results."""
import glob
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[2] / "tasks" / "task-393492"
res = {}
for f in sorted(glob.glob(str(HERE / "control_results_*.json")), key=lambda p: ("final" in p, p)):
    res.update(json.loads(open(f).read()))


def sets(name):
    r = res.get(name, {})
    s = sorted({m.group(1) for l in r.get("failed", []) for m in [re.search(r"\[(hidden_\d)", l)] if m})
    return s


def nchecks(name):
    return res.get(name, {}).get("n_failed", "?")


def cohort_phrase(name):
    s = sets(name)
    return "all six cohorts" if len(s) == 6 else f"{len(s)} of the six cohorts ({', '.join(s)})"


crux = f"""Each shortcut fails where its crux bites (verifier controls on the six shipped hidden cohorts, below):
- the version-1 reference, which both pass5 models matched (homogeneous patients, routine visits only), fails on
  {cohort_phrase('v1_method')} ({nchecks('v1_method')} intensity checks);
- homogeneous patients with the urgent-visit model fail on {cohort_phrase('homog')} ({nchecks('homog')} checks);
- the nonparametric factor without the urgent-visit model fails on {cohort_phrase('no_urgent')} ({nchecks('no_urgent')} checks),
  and a gamma factor without it on {cohort_phrase('gamma_no_urgent')} ({nchecks('gamma_no_urgent')} checks);
- conditioning on the visit times fails on {cohort_phrase('ignore_visits')} ({nchecks('ignore_visits')} checks);
- taking the recorded condition as the truth fails on {cohort_phrase('no_misclass')} ({nchecks('no_misclass')} checks);
- one constant answer (the reference's estimate on development dataset 1) fails on {cohort_phrase('fixed_answer')}
  ({nchecks('fixed_answer')} checks): the rates vary by up to a factor of 2.9 between cohorts.
A parametric heterogeneity model is not among the shortcuts: in prototypes a gamma-distributed factor WITH the
urgent-visit model recovered the population means to within 0.06, so the heterogeneity crux is to model the factor
at all; its distributional form matters little for a mean. The comparator (two free atoms) passes for the same
reason."""
s = (TASK / "README.md").read_text(encoding="utf-8")
s = s.replace("CRUX_TEXT", crux)
o, c = res.get("oracle", {}), res.get("comparator", {})
runs = (f"The controls were graded from WSL on a 4-thread laptop, one verifier container at a time (the local Docker "
        f"VM has 1.9 GB of memory; two simultaneous fits plus another session's container were killed for lack of "
        f"memory before the reference's kernel was restructured, see `runs.txt`). The reference took {o.get('seconds', '?')} s "
        f"for the six hidden cohorts and the comparator {c.get('seconds', '?')} s. Every crux control fails through its "
        f"accuracy checks, none through a timeout. A verifier container's peak memory was 354 MB.\n"
        f"- **Exit-path isolation** passed on every path (ok, crash, no output, invalid JSON, timeout): no live runner "
        f"process, file or IPC object was left, and output was used only on exit 0 (`isolation_check.txt`).\n"
        f"- **Regeneration** in the verifier image is byte for byte (see Source of the expected values).\n\n"
        f"**Harbor** (local Docker, final code, run alone): oracle reward 1.0 with no exception (21 min 16 s "
        f"including `solve.sh` on the three development datasets); nop agent reward 0.0. An earlier Harbor run that "
        f"shared the 2 GB WSL VM with a control stream hung the VM and is not counted (`runs.txt`).")
s = s.replace("RUNS_TEXT", runs)
s = s.replace("(REGEN_TEXT)", "(checked 2026-10-22; sha256 of `ground_truth.json`: "
              "`990e7d04e93b8d4394ffb51e64c55976aac18320a2770ef247486d3d6991256a`, unchanged from version 1 because the "
              "scored generating intensities are unchanged)")
(TASK / "README.md").write_text(s, encoding="utf-8", newline="\n")
print(crux)
