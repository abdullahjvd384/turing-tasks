"""Merge the three verifier-graded control files of the final validation into evidence/control_results.json:
stream B (control_results.json), the live event-time controls (control_results_live.json) and the rerun of the correct
alternative twoexp (control_results_twoexp.json). The first twoexp run, killed on hidden_1 by the out-of-memory killer of the
1.9-GB Docker VM while the #381730 EM ran in the other stream, is kept under 'twoexp_first_run_vm_oom'."""
import json, os
EV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "evidence")
load = lambda n: json.load(open(os.path.join(EV, n)))  # noqa: E731
res = load("control_results.json")
if "twoexp_first_run_vm_oom" not in res:
    res["twoexp_first_run_vm_oom"] = res["twoexp"]
res.update(load("control_results_live.json"))
res["twoexp"] = load("control_results_twoexp.json")["twoexp"]
json.dump(res, open(os.path.join(EV, "control_results.json"), "w"), indent=1)
for k, v in res.items():
    print(f"{k:24s} reward={v['reward']} failed={v['n_failed']}/{v['n_passed'] + v['n_failed']} {v['seconds']:.0f}s")
