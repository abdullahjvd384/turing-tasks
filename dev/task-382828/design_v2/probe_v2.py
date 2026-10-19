"""Design probe for #382828 v2: for candidate hidden specs (a base spec of gen_v2.SPECS plus overrides), simulate
a file with gen_v2 and fit it with
  * ref_irr  - the v2 reference (infection only in the irrigation cell; SEARCH/SPAN from the environment),
  * ref_day  - the same reference without the irrigation information (exposure spread over the whole day),
  * gpt      - GPT-6's #392871 estimator (stand-in for a model that solved v1), run unchanged on renamed files.
usage: python probe_v2.py <candidates.json> <n_seeds> [methods, default ref_irr,ref_day,gpt]
candidates: {label: {"base": "hidden_k", "set": {...overrides...}}}"""
import copy, json, os, subprocess, sys, tempfile, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gen_v2 as G  # noqa: E402
import estimate_v2 as R  # noqa: E402

PROXY = HERE.parent / "evidence" / "proxy_models"
COLS = {"plant_id": "claim_id", "arrival": "check_in", "dispatch": "check_out", "symptom": "failure", "report": "claim"}
CANDS = json.loads(Path(sys.argv[1]).read_text())
METHODS = (sys.argv[3] if len(sys.argv) > 3 else "ref_irr,ref_day,gpt").split(",")


def run_proxy(model, td, raw, S, T, TB):
    dd = Path(td) / f"p_{model}"; dd.mkdir()
    pd.DataFrame(raw, columns=list(COLS)).rename(columns=COLS).to_csv(dd / "claims.csv", index=False)
    (dd / "portal.json").write_text(json.dumps({"portal_start_day": S, "export_day": T, "last_checkout_day": TB}))
    out = Path(td) / f"o_{model}.json"
    subprocess.run([sys.executable, str(PROXY / model / "estimate.py"), "--data-dir", str(dd), "--output", str(out)],
                   cwd=td, stdin=subprocess.DEVNULL, capture_output=True, text=True)
    o = json.loads(out.read_text())
    return o["median"], o["q95"]


def one(job):
    label, seed = job
    c = CANDS[label]
    s = copy.deepcopy(G.SPECS[c["base"]]); s.update(c["set"])
    t = G.truth(s); S, T, TB = s["S"], s["T"], s["TB"]
    out = []
    with tempfile.TemporaryDirectory() as td:
        G.write_dataset(Path(td), s, 7_000_000 + 1000 * seed + sum(map(ord, label)))
        raw = np.loadtxt(Path(td) / "reports.csv", delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
        p = R.delay_pmf(raw[:, 3], raw[:, 4], S, T)
        cell = R.irrigation_cell(Path(td))
        for m in METHODS:
            t0 = time.time()
            if m == "ref_irr":
                med, q = R.fit(R.ReportList(raw[:, 1], raw[:, 2], raw[:, 3], T, p, S, cell), TB)
                extra = f" sel={R.selected}"
            elif m == "ref_day":
                med, q = R.fit(R.ReportList(raw[:, 1], raw[:, 2], raw[:, 3], T, p, S, None), TB)
                extra = f" sel={R.selected}"
            else:
                med, q = run_proxy({"gpt": "gpt392871", "opus": "opus392871"}[m], td, raw, S, T, TB)
                extra = ""
            out.append(f"{m} {med - t['median']:+.3f}/{q - t['q95']:+.3f}{extra} ({time.time() - t0:.0f}s)")
    return f"{label:14s} s{seed}: " + "   ".join(out)


if __name__ == "__main__":
    jobs = [(l, k) for k in range(int(sys.argv[2])) for l in CANDS]
    with Pool(int(os.environ.get("NPROC", "3"))) as pool:
        for line in pool.imap_unordered(one, jobs):
            print(line, flush=True)
