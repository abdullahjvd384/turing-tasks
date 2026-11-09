"""Class-edge attack of #404510: catalogs at the edges of the stated class (instruction ranges), simulated with the
shipped generator. usage: python edge_specs.py <out_dir> [seed_offset]
  edge_A  kernel and level edge: p = 1.2, c = 0.015 d (flattest stated kernel), fluid pulses decaying at the
          persistence bound (theta = 20 d: corr = exp(-u/20) >= 1 - u/20) with level sd/mean 0.9
  edge_B  productivity and masking edge: alpha = 1.95 with b = 0.9 (alpha closest to beta), branching ratio 0.7,
          delta = 4.0, kappa = 0.9 (strongest stated masking)
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tasks" / "task-404510" / "tests"))
import generate_data as g  # noqa: E402

EDGES = {
    "edge_A": dict(seed=9101, level=dict(form="pulses", r=1 / 45.0, theta=20.0, b0=0.40),
                   b=1.00, alpha=1.60, n=0.60, c=0.015, p=1.20, delta=4.40, kappa=0.75),
    "edge_B": dict(seed=9102, level=dict(form="episodes", r=1 / 50.0, D=40.0, sa=0.5, b0=0.50),
                   b=0.90, alpha=1.95, n=0.70, c=0.005, p=1.30, delta=4.00, kappa=0.90),
}

if __name__ == "__main__":
    out = Path(sys.argv[1])
    off = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    truth = {}
    for name, spec in EDGES.items():
        t, m, par, rec = g.simulate(spec, spec["seed"] + 1000 * off)
        d = out / ("d_%s" % name)
        g.write_csv(d / "catalog.csv", "time,magnitude", ["%.7f,%.2f" % (a, b + g.M0) for a, b in zip(t[rec], m[rec])])
        g.write_csv(d / "record.csv", "start,end", ["%.7f,%.7f" % (0.0, g.T_END)])
        truth[name] = g.truth_of(spec, t, m, par, rec)
        truth[name]["n_recorded"] = int(rec.sum())
    (out / "edge_truth.json").write_text(json.dumps(truth, indent=1))
    print(json.dumps(truth, indent=1))
