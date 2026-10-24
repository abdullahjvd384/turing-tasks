"""solution/evidence/facts.txt: per dataset, the stated restrictions as realised by the generator and the data
features that identify the scored changes (computed from tests/generate_data.py's SPECS and the written files)."""
import json, sys
import numpy as np
sys.path.insert(0, "tasks/task-393545/tests")
import generate_data as G
facts = json.load(open("dev/task-393545/evidence/facts_gen.json"))
lines = ["Facts of every dataset (tests/generate_data.py; rate = replacements per van-month).",
         "stated class: c non-increasing in tread, c(8.0) = 0, c <= 400; R_i in [300, 1500]; beta in [0.90, 0.995]; "
         "monthly loss 0.0-1.0 mm in 0.2 mm steps; Gumbel shocks", ""]
for name, spec in G.SPECS.items():
    rng = np.random.default_rng(spec["seed"])
    c, R, uniq, inv, F, x, d = G.simulate(spec, rng)
    p = spec["programme"]; A, S, E = p["announced_month"], p["first_month"], p["last_month"]
    pre = d[:, :A - 1].mean(); lead = d[:, A - 1:S - 1].mean(); win = d[:, S - 1:E].mean(); post = d[:, E:E + 6].mean()
    cyc = d.sum(1)
    f = facts[name]
    lines.append(f"{name}: vans {f['vans']}, months {f['months']}, replacements {f['replacements']} "
                 f"({cyc.min()}-{cyc.max()} per van, mean {cyc.mean():.1f}); forced at 1.6 mm {f['forced_share']:.3f}; "
                 f"R_i in [{f['R_min']:.0f}, {f['R_max']:.0f}] ({spec['R'][0]}); beta {spec['beta']}; sigma {spec['sigma']}; "
                 f"max keep cost {f['c_max']:.1f}; keep-cost form {spec['cost'][0]}")
    lines.append(f"    programme: bonus {p['bonus_eur']} EUR for tread <= {p['max_tread_mm']} mm in months {S}-{E}, announced "
                 f"month {A}; rate before announcement {pre:.4f}, announcement-to-start {lead:.4f}, during {win:.4f}, "
                 f"6 months after {post:.4f}")
    lines.append(f"    schemes: {json.dumps(spec['schemes'])}; true change_1 {f['change_1']:+.6f}, change_2 {f['change_2']:+.6f}")
open("tasks/task-393545/solution/evidence/facts.txt", "w", newline="\n").write("\n".join(lines) + "\n")
print("\n".join(lines))
