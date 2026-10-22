"""Finish v4: merge the control results, put the controls table into the README, ship control_results.txt.
usage: python finish_v4.py"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[2] / "tasks" / "task-393545"
out = subprocess.run([sys.executable, str(HERE / "merge_controls.py")], capture_output=True, text=True).stdout
(HERE / "control_table.txt").write_text(out, encoding="utf-8")
(TASK / "solution" / "evidence" / "control_results.txt").write_text(out, encoding="utf-8")
table = out[:out.index("\nall controls")].rstrip() if "\nall controls" in out else None
if table is None:
    print(out)
    sys.exit("controls not all as expected: README left unchanged")
note = ("All rows were graded with the final verifier (tolerances 0.12 / 0.30) except the first two: the reference and\n"
        "the independent comparator were graded with the tighter calibration bounds 0.06 / 0.23 before the profile scan\n"
        "widened them; passing the tighter bounds implies passing the final ones. Per-run times on the shared machine:\n"
        "the reference 3,053 s and the comparator 5,293 s for six datasets; one reference run takes 2-11 minutes on one\n"
        "free core (Reference solution).\n\n")
readme = (TASK / "README.md").read_text(encoding="utf-8")
assert "CONTROLS_TABLE" in readme
readme = readme.replace("CONTROLS_TABLE", note + table)
(TASK / "README.md").write_text(readme, encoding="utf-8", newline="\n")
print(out[out.index("\nall controls"):].splitlines()[1])
print("README table written")
