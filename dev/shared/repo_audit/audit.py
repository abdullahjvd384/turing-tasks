"""Audit: what evidence do the 71 approved official TB-Science tasks ship? (files + README content)."""
import json
import re

idx = json.load(open("index.json"))
tasks, files = idx["tasks"], idx["files"]

FILE_CATS = {
    "authoring/ folder": r"^authoring/",
    "evidence files (any)": r"(^|/)evidence/|calibrat|baseline|control|negative|identifiab|validation",
    "baseline / control / negative-control result files": r"(baseline|control|negative|ablation|naive|shortcut)[^/]*\.(json|csv|txt|md|jsonl|log)$",
    "calibration result files": r"calibrat[^/]*\.(json|csv|txt|md|jsonl)$",
    "identifiability files": r"identifiab",
    "independent comparator / witness": r"(independent|witness|comparator|alternative)",
    "Harbor job / trial run records": r"(^|/)(jobs|trials?|runs?)/|result\.json$|trajectory|harbor[^/]*\.(json|log|txt)$",
    "oracle run record": r"oracle[^/]*\.(json|log|txt)$|evaluate_oracle",
    "generator shipped (provenance / tests)": r"(generate|generator|make_data|simulate)[^/]*\.py$",
}
README_CATS = {
    "## Difficulty section": r"^#+\s*Difficulty",
    "## Reference solution section": r"^#+\s*(Reference solution|Solution)",
    "## Verification section": r"^#+\s*Verification",
    "mentions baselines / naive / incomplete methods failing": r"baseline|naive|incomplete|shortcut|textbook",
    "mentions controls / negative controls": r"negative control|controls? (table|suite)|\bcontrols?\b",
    "mentions calibration of tolerances": r"calibrat",
    "mentions identifiability": r"identifiab",
    "mentions oracle pass / margin": r"oracle",
    "mentions an independent / alternative correct method": r"independent(ly)? (check|implementation|method|solver|witness)|alternative (estimat|method|implementation)",
    "reports model / agent trial results (pass rates, frontier models)": r"(pass@|pass rate|frontier model|claude|gpt|gemini|opus|sonnet|\bagents? (fail|solv|pass))",
    "reports Harbor run results": r"harbor (run|job|oracle)|harbor run",
    "has a results TABLE of baselines/controls": r"\|.*(baseline|control|naive|method).*\|",
    "states 'Not run' / limitations": r"not run|limitation",
}
rows = []
for t in tasks:
    fl = files[t]
    rd = open("readmes/" + t.replace("/", "__") + ".md", encoding="utf-8").read()
    f = {k: [x for x in fl if re.search(v, x, re.I)] for k, v in FILE_CATS.items()}
    r = {k: bool(re.search(v, rd, re.I | re.M)) for k, v in README_CATS.items()}
    rows.append(dict(task=t, readme_lines=rd.count("\n"), files=f, readme=r))
json.dump(rows, open("audit_rows.json", "w"), indent=1)
n = len(rows)
print(f"Approved tasks audited: {n}\n\nFILES shipped (tasks with at least one matching file):")
for k in FILE_CATS:
    c = sum(1 for r in rows if r["files"][k]); print(f"  {c:3d}/{n}  {k}")
print("\nREADME content:")
for k in README_CATS:
    c = sum(1 for r in rows if r["readme"][k]); print(f"  {c:3d}/{n}  {k}")
L = sorted(r["readme_lines"] for r in rows)
print(f"\nREADME length (lines): median {L[n // 2]}, quartiles {L[n // 4]}-{L[3 * n // 4]}, max {L[-1]}")
