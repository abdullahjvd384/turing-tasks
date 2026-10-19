"""Compose logs/profile_quantiles.log for the final #382838 files: hidden_1, 3, 5 from the full run on the v6 data
(logs/profile_quantiles_run.log; those files did not change), hidden_2, 4, 6 from the candidate runs whose files are
byte-identical to the final ones (logs/cand_h2a.log, cand_h4a.log, cand_h6a.log)."""
import re
from pathlib import Path

LOGS = Path(__file__).resolve().parent / "logs"


def blocks(text):
    out, cur = {}, None
    for line in text.splitlines():
        m = re.match(r"^(hidden_\d): free fit", line)
        if m:
            cur = m.group(1); out[cur] = [line]
        elif cur and "pinned" in line:
            out[cur].append("   " + line.strip())
    return out


full = blocks((LOGS / "profile_quantiles_run.log").read_text(encoding="utf-8"))
merged = {k: full[k] for k in ("hidden_1", "hidden_3", "hidden_5")}
for name, f in (("hidden_2", "cand_h2a.log"), ("hidden_4", "cand_h4a.log"), ("hidden_6", "cand_h6a.log")):
    merged[name] = blocks((LOGS / f).read_text(encoding="utf-8"))[name]
assert all(len(v) == 5 for v in merged.values()), {k: len(v) for k, v in merged.items()}
ok = all("TOO CLOSE" not in l for v in merged.values() for l in v)
mins = min(float(x) for v in merged.values() for l in v[1:] for x in re.findall(r"nll \+([\d.]+), penalised \+([\d.]+)", l)[0])
head = ("Profile likelihood of the scored quantiles on the hidden files of task-382838 (tolerances: median 0.3, 95th "
        "percentile 0.5); reference model with every relative-risk factor free. hidden_2, hidden_4 and hidden_6 on their "
        "final data (2026-10-19: hidden_2 and hidden_6 with a declining intake profile, hidden_4 with more one-day stays, "
        "adopted after this check found the earlier versions too weakly determined).")
summary = ("ALL FILES PASS: every boundary point (truth +- tolerance) is at least 3.0 units worse than the best fit"
           if ok else "SOME FILES FAIL")
t025 = blocks((LOGS / "profile_t025_h5.log").read_text(encoding="utf-8"))["hidden_5"]
tail = ("\n\nWhy the median tolerance is not 0.25 (rule (d)): the same check on hidden_5 with tolerances 0.25 / 0.50:\n"
        + "\n".join(t025) + "\n-> truth + 0.25 is within 3.0 units of the best fit, so 0.25 fails (d); 0.30 is the "
        "smallest multiple of 0.05 that passes.\n")
(LOGS / "profile_quantiles.log").write_text(head + "\n\n" + "\n".join("\n".join(merged[k]) for k in sorted(merged))
                                           + "\n\n" + summary + tail, encoding="utf-8")
print(summary, "smallest", mins)
