"""Build the README controls table from controls_summary.txt and the per-control runs_*.json."""
import json, statistics, sys
from pathlib import Path
ev = Path(sys.argv[1])
exp = {}
for line in Path(__file__).with_name("expected.txt").read_text().splitlines():
    n, e, what = line.split(" ", 2)
    exp[n] = (int(e), what)
got = {}
for line in (ev / "controls_summary.txt").read_text().splitlines():
    n = line.split()[0]
    got[n] = line.split("reward=")[1].split()[0]
rows = ["| Control | What it does | Expected | Reward | Median time ratio per dataset (solver / reference) |",
        "|---|---|---|---|---|"]
for n, (e, what) in exp.items():
    ratio = ""
    p = ev / f"runs_{n}.json"
    if p.is_file():
        d = json.loads(p.read_text())
        rs = []
        for ds, v in d.items():
            if v["cand"] and all(r["error"] is None for r in v["cand"]):
                rs.append(statistics.median(r["wall"] for r in v["cand"]) / statistics.median(r["wall"] for r in v["ref"]))
            else:
                rs.append(None)
        ratio = ", ".join("-" if r is None else f"{r:.2f}" for r in rs)
    rows.append(f"| `{n}` | {what} | {e} | {got.get(n, 'not run')} | {ratio} |")
print("\n".join(rows))
