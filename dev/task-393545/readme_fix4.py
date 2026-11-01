"""Insert the controls table and the margins paragraph into README.md (oracle row filled by readme_fix5.py)."""
from pathlib import Path

p = Path("tasks/task-393545/README.md")
s = p.read_text(encoding="utf-8")
table = Path("dev/task-393545/evidence/ctab.txt").read_text(encoding="utf-8").strip()
table = table.replace("a linear Hawkes fit with the hidden level (#381730's reference)", "a linear Hawkes EM with the hidden level handled exactly")
margins = (
    "Two correct methods that differ from the oracle score 1 (graded by replay): the comparator and the AR-level "
    "variant.\nEvery control that omits a crux scores 0 (worst check / tolerance per hidden file, `control_margins.txt`): "
    "`noeff`\n4.2 to 11.8 on all six files, GPT-6's smoother 3.2 to 11.9 on all six files at every width, `rho_capped` "
    "5.2 and 2.2\non the two most supercritical files (0.98 on hidden_2), `nolevel` 1.45 to 3.40 on three files (0.55 to "
    "0.99 on the\nothers). The two depression-form shortcuts score 0 but only narrowly (`tm` 1.01 and 1.23, `renewal` "
    "1.29 and 1.89, each\non two files; 0.28 to 0.98 on the rest), which is why the depression form is not claimed as a "
    "crux (Difficulty, item 3).\nStated plainly: an agent that models depression flexibly, never constrains rho and "
    "handles the level can pass."
)
assert "CONTROLS_TABLE_TBD" in s and "MARGINS_TBD" in s
s = s.replace("CONTROLS_TABLE_TBD", table).replace("MARGINS_TBD", margins)
p.write_text(s, encoding="utf-8", newline="\n")
print("inserted; remaining placeholders:", [w for w in ("TBD", "ORACLE_REWARD", "ORACLE_FAILED") if w in s])
