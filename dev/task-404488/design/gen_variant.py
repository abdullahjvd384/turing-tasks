"""Test-only variants of a specification: JSON overrides merged into the spec (never shipped).
usage: python gen_variant.py SPEC OUT OFFSET '{"cm": {"p": 0.0}}'"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tasks" / "task-404488" / "tests"))
import generate_data as G  # noqa: E402
name, out, off, ov = sys.argv[1], sys.argv[2], int(sys.argv[3]), json.loads(sys.argv[4])
spec = dict(G.SPECS[name])
for k, v in ov.items():
    spec[k] = dict(spec[k], **v) if isinstance(v, dict) else v
r = G.run_one("x", out, offset=off, specs={"x": spec})
print(out, r["n_calls"])
