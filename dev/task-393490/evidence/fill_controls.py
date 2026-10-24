"""Insert the controls table and the timing/regeneration lines into the README (task 393490, two-path version)."""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
README = HERE.parents[2] / "tasks" / "task-393490" / "README.md"
table = subprocess.run([sys.executable, str(HERE / "controls_table.py")], capture_output=True, text=True).stdout
rows = "\n".join(l for l in table.splitlines() if l.startswith("|"))
res = json.loads((HERE / "control_results.json").read_text())
s = README.read_text(encoding="utf-8")
ok = all(r["as_expected"] for r in res.values()) and not any(r["reward_json_present"] for r in res.values())
if "«CONTROLS»" in s:
    s = s.replace("«CONTROLS»", rows + "\n\n" + ("Every control is as expected and none left a `reward.json`." if ok
                                                 else "SOME CONTROL IS NOT AS EXPECTED"))
o = res.get("oracle")
if o and "«TIMING»" in s:
    s = s.replace("«TIMING»", f"In the real verifier image (2 CPUs) the five hidden datasets took {o['seconds']:,.0f} s "
                              f"({o['seconds'] / 5:,.0f} s per dataset) beside another verifier container.")
log = (HERE / "logs" / "image_checks_final.log").read_text()
if "REGEN_HIDDEN_IDENTICAL" in log and "REGEN_DEV_IDENTICAL" in log and "«REGEN»" in s:
    sha = [l.split()[0] for l in log.splitlines() if l.endswith("ground_truth.json")][0]
    s = s.replace("«REGEN»", "Running `python3 /tests/generate_data.py /tmp/regen` inside the verifier image reproduces "
                             f"every dataset and `ground_truth.json` byte for byte (sha256 `{sha}`).")
README.write_text(s, encoding="utf-8", newline="\n")
print("remaining markers:", [m for m in ("«TIMING»", "«REGEN»", "«CONTROLS»") if m in s], "all as expected:", ok)
