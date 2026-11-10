"""Test-only realisations at lower call density: N_DAYS days and base rates x factor (never shipped)."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tasks" / "task-404488" / "tests"))
import generate_data as G  # noqa: E402
name, out, days, fac, off = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5])
G.N_DAYS = days; G.T_END = days * G.DAY
spec = dict(G.SPECS[name]); spec["base"] = [b * fac for b in spec["base"]]
r = G.run_one("x", out, offset=off, specs={"x": spec})
print(out, r["n_calls"])
