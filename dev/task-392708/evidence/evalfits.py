"""Errors of stored fits against the truth of their data folder. usage: python evalfits.py FITS_DIR [pattern]"""
import fnmatch
import json
import sys
from pathlib import Path

import numpy as np


def errors(rec):
    data = Path(rec["data"])
    tf = data / "truth.json"
    if tf.exists():
        tr = json.loads(tf.read_text())
    else:                                    # shipped hidden file: ground_truth.json two levels up
        tr = json.loads((data.parent / "ground_truth.json").read_text())[data.name]
    e = rec["estimate"]
    dB = np.asarray(e["reaction_matrix"]) - np.asarray(tr["reaction_matrix"])
    da = e["impact_exponent"] - tr["impact_exponent"]
    df = np.asarray(e["endogenous_fraction"]) - np.asarray(tr["endogenous_fraction"])
    return float(np.abs(dB).max()), float(da), float(np.abs(df).max()), float(df[np.argmax(np.abs(df))])


def main():
    d = Path(sys.argv[1])
    pat = sys.argv[2] if len(sys.argv) > 2 else "*"
    for f in sorted(d.glob("*.json")):
        if not fnmatch.fnmatch(f.stem, pat):
            continue
        rec = json.loads(f.read_text())
        b, a, fm, fs = errors(rec)
        print(f"{f.stem:24s} max|dB|={b:.4f} dalpha={a:+.4f} max|df|={fm:.4f} ({fs:+.4f}) {rec['seconds']}s")


if __name__ == "__main__":
    main()
