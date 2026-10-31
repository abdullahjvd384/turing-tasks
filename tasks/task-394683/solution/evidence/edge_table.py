"""Class-edge attack table: the reference on the edge specifications (edge_specs.py, two realisations each), from
c.jsonl. usage: python edge_table.py > ../../../tasks/task-394683/solution/evidence/edge_stress.txt"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
recs = [json.loads(l) for l in open(HERE / "c.jsonl") if l.strip()]
print("Reference (solution/estimate.py) on the class-edge specifications of edge_specs.py (seeds 9101/10101, 9102/10102)")
print("data            | trades | secs | max|dA| | d rho   | max|df|")
worst = [0.0, 0.0, 0.0]
for r in sorted((r for r in recs if r["label"] == "ref" and "edge" in r["data"]), key=lambda r: r["data"]):
    tr = json.load(open(HERE.parent / r["data"].replace("\\", "/") / "truth.json"))
    print(f"{r['data'].replace(chr(92), '/'):15s} | {tr['n_trades']:6d} | {r['secs']:4.0f} | {r['maxA']:.4f}  | {r['drho']:+.4f} | {r['maxf']:.4f}")
    worst = [max(worst[0], r["maxA"]), max(worst[1], abs(r["drho"])), max(worst[2], r["maxf"])]
print(f"worst: {worst[0]:.4f} / {worst[1]:.4f} / {worst[2]:.4f}")
