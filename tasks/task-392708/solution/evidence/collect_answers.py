"""Builds the stored answers used by controls.py from the job records of run_queue.py (#392708):
  oracle_answers.json  reference estimates of the six shipped hidden files, keyed by SHA-256 of trades.csv
                       (with "order" = hidden index, for the permuted control)
  replay_answers.json  {control: {sha256: estimate}} for the NEGATIVE science controls only
  fixed_answer.json    the reference's estimate of development dataset 1
The SHA-256 in every record was taken by run_queue.py from the file the fit read; it is checked here against the
shipped hidden files (hidden_trades.csv is handed to the program as trades.csv, byte for byte).

usage: python collect_answers.py FITS_DIR OUT_DIR
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1] if (HERE.parents[1] / "tests").is_dir() else HERE.parents[2] / "tasks" / "task-392708"
NEG = ("pertrade", "twostage", "novol", "aggregate2", "plain", "nolevel", "smoother_s6", "gpt_s3", "gpt_s15")


def main(fits, out):
    fits, out = Path(fits), Path(out)
    sha = {}
    for k in range(1, 7):
        p = TASK / "tests" / "data" / f"hidden_{k}" / "hidden_trades.csv"
        sha[k] = hashlib.sha256(p.read_bytes()).hexdigest()
    oracle, replay = {}, {m: {} for m in NEG}
    for k in range(1, 7):
        rec = json.loads((fits / f"ref_hidden_{k}.json").read_text())
        assert rec["sha256"] == sha[k], f"hidden_{k}: stored reference fit read another file"
        oracle[sha[k]] = dict(rec["estimate"], order=k)
        for m in NEG:
            f = fits / f"{m}_hidden_{k}.json"
            if f.exists():
                r = json.loads(f.read_text())
                assert r["sha256"] == sha[k], f"{m} hidden_{k}: another file"
                e = r["estimate"]
                replay[m][sha[k]] = {key: e[key] for key in ("reaction_matrix", "impact_exponent",
                                                              "endogenous_fraction")}
    fixed = json.loads((fits / "ref_dev_1.json").read_text())["estimate"]
    (out / "oracle_answers.json").write_text(json.dumps(oracle, indent=1), encoding="utf-8")
    (out / "replay_answers.json").write_text(json.dumps(replay, indent=1), encoding="utf-8")
    (out / "fixed_answer.json").write_text(json.dumps(fixed, indent=1), encoding="utf-8")
    print("oracle", len(oracle), "replay", {m: len(v) for m, v in replay.items()})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
