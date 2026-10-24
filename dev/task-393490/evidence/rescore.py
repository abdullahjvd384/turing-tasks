"""Re-score reference fits recorded with their theta (r = 0) against the CURRENT target of each spec, and write the
answer files the exploit / isolation controls use.

usage: python rescore.py <ref records.jsonl> [...]
  -> ref_r0_rescored.jsonl, oracle_answers.json (keyed by the target), fixed_answer.json
(The start extension a of four specs was changed after their reference fits had started; the fit does not depend
on a, b or f*, only the final quadrature does.)"""
import json
import math
import sys
from pathlib import Path

import calibrate as Cb

O, G = Cb.O, Cb.G
HERE = Path(__file__).resolve().parent

recs = [json.loads(l) for p in sys.argv[1:] for l in open(p) if l.strip()]
answers, out = {}, []
for rec in recs:
    if rec.get("method") != "ref" or rec.get("r") != 0 or "theta" not in rec:
        continue
    segs, conds, s = Cb.data_for(rec["name"], 0)
    m = O.Model(segs, conds, rec["lo"], rec["hi"], rec["xl"], rec["xr"])
    import numpy as np
    tab, tba = m.mfpt(np.array(rec["theta"]), s["target"], s["a"], s["b"])
    tr = G.truth(rec["name"])
    new = dict(rec, tau_ab_ms=tab, tau_ba_ms=tba, err_ln_tau_ab=math.log(tab / tr["tau_ab_ms"]),
               err_ln_tau_ba=math.log(tba / tr["tau_ba_ms"]))
    out.append(new)
    answers[f"{float(s['target']):.3f}_{float(s['a']):.3f}_{float(s['b']):.3f}"] = {"tau_ab_ms": tab, "tau_ba_ms": tba}
    if rec["name"] == "dataset_1":
        (HERE / "fixed_answer.json").write_text(json.dumps({"tau_ab_ms": tab, "tau_ba_ms": tba}, indent=1))
    print(rec["name"], f"err {new['err_ln_tau_ab']:+.4f} {new['err_ln_tau_ba']:+.4f}")
with open(HERE / "ref_r0_rescored.jsonl", "w", encoding="utf-8") as fh:
    for r in out:
        fh.write(json.dumps(r) + "\n")
(HERE / "oracle_answers.json").write_text(json.dumps(answers, indent=1))
