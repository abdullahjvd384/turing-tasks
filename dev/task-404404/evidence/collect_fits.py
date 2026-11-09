"""Collect every calibration fit of the correct methods (reference, independent alternative, exact_variant) with its
truth, for tasks/task-404404/solution/evidence/calibrate_table.py.

Fits: dev/task-404404/evidence/val3/ (reference and independent on 18 validation realisations, k1 and k2) and
dev/task-404404/evidence/cal/ (reference, independent and exact_variant on the six shipped hidden files; exact_variant on
the nine k1 realisations).

usage: python collect_fits.py OUT.json
"""
import glob
import json
import os
import sys

NAMES = {"ref": "ref", "ind": "independent", "exact": "exact_variant"}
rows = []
for d in ("dev/task-404404/evidence/val3", "dev/task-404404/evidence/cal"):
    for f in sorted(glob.glob(os.path.join(d, "*__*.json"))):
        tag, ds = os.path.basename(f)[:-5].split("__")
        if tag not in NAMES or os.path.getsize(f) == 0:
            continue
        tdir = "dev/task-404404/shipped" if ds.startswith("hidden_") else "dev/task-404404/val"
        where = "shipped" if ds.startswith("hidden_") else "val"
        rows.append({"method": NAMES[tag] + ("" if where == "shipped" else "_" + ds[:2]), "dataset": f"{where}/{ds}",
                     "answer": json.load(open(f)), "truth": json.load(open(f"{tdir}/{ds}/truth.json"))})
# fits of the correct methods inside the verifier image (same seeds, Linux numerics: another realisation of each chain)
E = "tasks/task-404404/solution/evidence"
gt = json.load(open("tasks/task-404404/tests/data/ground_truth.json"))
# (the graded oracle run itself is NOT used: tolerances never come from what the oracle gets; the reference enters
# through other seeds run in the image, solution/evidence/image_seeds.py)
for method, diag in (("independent_verifier_image", f"{E}/logs/independent/diagnostics.json"),
                     ("exact_variant_verifier_image", f"{E}/logs/exact_variant/diagnostics.json")):
    if not os.path.exists(diag):
        print("missing", diag); continue
    for ds, rec in json.load(open(diag)).items():
        o = rec["output"]
        ans = {"response_matrix": [[float(x) for x in row] for row in o["response_matrix"]],
               "response_fraction": [float(x) for x in o["response_fraction"]],
               "salience_variance": float(o["salience_variance"])}
        rows.append({"method": method, "dataset": f"shipped/{ds}", "answer": ans, "truth": gt[ds]})
for f in sorted(glob.glob(f"{E}/image_seeds/ref_seed*__hidden_*.json")):
    tag, ds = os.path.basename(f)[:-5].split("__")
    rows.append({"method": tag + "_image", "dataset": f"shipped/{ds}", "answer": json.load(open(f)), "truth": gt[ds]})
json.dump(rows, open(sys.argv[1], "w"))
print(len(rows), "fits")
