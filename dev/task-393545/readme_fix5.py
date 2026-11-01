"""Fill the README validation paragraph and the oracle row from solution/evidence/validation.txt (final version)."""
from pathlib import Path

p = Path("tasks/task-393545/README.md")
s = p.read_text(encoding="utf-8")
val = (
    "Offline oracle run: the agent image (`docker run --network none`, 2 CPUs,\n"
    "4096 MB) runs `solution/solve.sh`, which installs `estimate.py` (sha256 identical to `solution/estimate.py`) and\n"
    "runs it on the three development datasets: exit 0, 534 s (two Docker streams sharing this laptop). Five verifier\n"
    "runs on that identical oracle artifact: reward 1 each (28 of 28 checks), identical pytest outcomes and\n"
    "byte-identical `diagnostics.json`; 345 s for a session of six datasets when run alone (about 57 s per dataset,\n"
    "limit 600 s), 750 to 1290 s when sharing the machine with other containers. Errors on the hidden files: at most\n"
    "0.056 (matrix entry), 0.031 (spectral radius), 0.020 (fraction). Reward fault probes: a test module that fails\n"
    "to import, the test-session backstop (shortened to 20 s), SIGTERM and SIGKILL of the verifier during the first\n"
    "estimator run all leave `reward.txt = 0`. The exit-path isolation check passes on every path (ok, crash, missing\n"
    "and invalid output, timeout, CPU, memory and disk limits). Regeneration inside the verifier image reproduces\n"
    "every hidden and development file and `ground_truth.json` byte for byte. All controls below were graded on this\n"
    "final version of `tests/`."
)
assert "VALIDATION_TBD" in s
s = s.replace("VALIDATION_TBD", val)
s = s.replace("| 1 | ORACLE_REWARD | ORACLE_FAILED |", "| 1 | 1 | 0 of 28 |")
p.write_text(s, encoding="utf-8", newline="\n")
print("remaining placeholders:", [w for w in ("TBD", "ORACLE_") if w in s])
