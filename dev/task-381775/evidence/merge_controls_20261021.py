"""Merge the 2026-10-21 control streams (final verifier) into control_results.json. Later streams
override earlier ones (re-runs on a quieter machine): A < B < C < D. Controls not re-graded keep their
earlier record and verifier_version label."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
LABEL = "2026-10-21 final verifier (package allowlist, strict offline probe, exact parsing, input outside the empty working directory; uploaded)"
main = json.loads((HERE / "control_results.json").read_text())
superseded = {}
for part in "ABCD":
    f = HERE / f"control_results_{part}.json"
    if not f.exists():
        continue
    for name, rec in json.loads(f.read_text()).items():
        if name in main and main[name].get("verifier_version", "").startswith("2026-10-21"):
            superseded.setdefault(name, []).append({k: main[name][k] for k in ("reward", "seconds", "failed")})
        rec["verifier_version"] = LABEL
        rec["stream"] = part
        main[name] = rec
for name, old in superseded.items():
    main[name]["earlier_runs_same_verifier"] = old
(HERE / "control_results.json").write_text(json.dumps(main, indent=1))
bad = {k: (v["reward"], v.get("expected_reward")) for k, v in main.items() if not v.get("as_expected", True)}
print(len(main), "controls;", sum(v.get("verifier_version", "").startswith("2026-10-21") for v in main.values()),
      "on the final verifier; not as expected:", bad)
