"""Summarise the final-version validation (final_validation.sh): offline oracle run, five verifier runs on the
identical oracle artifact, the two correct alternatives, reward fault probes. Writes logs/v11/final_validation.txt.
usage: python summarize_final.py"""
import hashlib
import json
from pathlib import Path

V = Path(__file__).parent / "logs" / "v11"
out = []
off = (V / "offline_oracle.log").read_text(encoding="utf-8", errors="replace").splitlines()
out.append("== offline oracle run (agent image, docker run --network none, bash /solution/solve.sh)")
for ln in off:
    if ln.startswith(("dataset_", "offline oracle:")):
        out.append(ln)
    elif "estimate.py" in ln:                         # sha256 lines: keep the digest, not the local path
        digest, path = ln.split(None, 1)
        out.append(f"{digest}  " + ("oracle artifact /root/estimator/estimate.py" if "oracle_artifact" in path
                                    else "solution/estimate.py"))
out.append("")
out.append("== five verifier runs on the identical oracle artifact")
diags, outcomes = [], []
for r in range(1, 6):
    d = V / f"det_{r}"
    raw = (d / "diagnostics.json").read_bytes()
    diags.append(raw)
    ctrf = json.loads((d / "ctrf.json").read_text())
    tests = sorted((t["name"], t["status"]) for t in ctrf["results"]["tests"])
    # pytest -rA prints one PASSED/FAILED line per check (27); CTRF groups the parametrized checks by function (7)
    lines = (d / "pytest_stdout.txt").read_text(encoding="utf-8", errors="replace").splitlines()
    checks = sorted(ln.split(" - ")[0] for ln in lines if ln.startswith(("PASSED ", "FAILED ", "ERROR ")))
    outcomes.append((tests, checks))
    s = ctrf["results"]["summary"]
    npass = sum(c.startswith("PASSED ") for c in checks)
    out.append(f"run {r}: reward {(d / 'reward.txt').read_text().strip()}, pytest checks {npass} passed of {len(checks)}, "
               f"CTRF test functions {s['passed']} passed / {s['failed']} failed, "
               f"diagnostics.json sha256 {hashlib.sha256(raw).hexdigest()[:16]}")
out.append(f"diagnostics.json identical in all five runs: {len(set(diags)) == 1}")
out.append(f"pytest per-check outcomes (27) and CTRF test functions (7) identical in all five runs: {all(o == outcomes[0] for o in outcomes)}")
out += [ln.strip() for ln in (V / "determinism.log").read_text(encoding="utf-8").splitlines()]
ref = json.loads(diags[0])
out.append("per hidden set (run 1; identical in every run): max |A error| / |rho error| / max |f error|")
for ds, rec in sorted(ref.items()):
    e = rec["abs_error"]
    out.append(f"  {ds}: {e['branching_matrix_max']:.4f} / {e['spectral_radius']:.4f} / {e['endogenous_fraction_max']:.4f}")
out.append("")
ctl = {}
for part in ("v11a", "v11b", "v11c"):
    f = Path(__file__).parent / f"control_results_{part}.json"
    if f.exists():
        ctl.update(json.loads(f.read_text()))
out.append("== every control (real verifier image, final code and verifier)")
for name, r in ctl.items():
    out.append(f"{name}: reward {r['reward']} (expected {r['expected_reward']}), {r['n_failed']} failed checks, {r['seconds']} s, reward.json present: {r['reward_json_present']}")
for name in ("full_imputation", "mmpp"):
    dg = ctl.get(name, {}).get("diagnostics")
    if not isinstance(dg, dict):
        continue
    out.append(f"{name} per hidden set: max |A error| / |rho error| / max |f error|; max difference from the reference (A / f)")
    for ds, rec in sorted(dg.items()):
        e = rec["abs_error"]
        a = [float(x) for row in rec["output"]["branching_matrix"] for x in row]
        b = [float(x) for row in ref[ds]["output"]["branching_matrix"] for x in row]
        fa = [float(x) for x in rec["output"]["endogenous_fraction"]]
        fb = [float(x) for x in ref[ds]["output"]["endogenous_fraction"]]
        out.append(f"  {ds}: {e['branching_matrix_max']:.4f} / {e['spectral_radius']:.4f} / {e['endogenous_fraction_max']:.4f}; "
                   f"{max(abs(x - y) for x, y in zip(a, b)):.4f} / {max(abs(x - y) for x, y in zip(fa, fb)):.4f}")
out.append("")
out.append("== reward fault probes (fault_probes.log)")
out += (V / "fault_probes.log").read_text(encoding="utf-8", errors="replace").splitlines()
out.append("")
out.append("== exit-path isolation (isolation_check.py, final verifier)")
out += (V / "isolation_check.log").read_text(encoding="utf-8", errors="replace").strip().splitlines()[-3:]
out.append("")
out.append("== regeneration in the verifier image")
out += (V / "regeneration.log").read_text(encoding="utf-8", errors="replace").strip().splitlines()
txt ="\n".join(out) + "\n"
(V / "final_validation.txt").write_text(txt, encoding="utf-8")
print(txt)
