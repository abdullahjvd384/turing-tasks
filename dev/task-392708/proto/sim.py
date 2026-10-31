"""Kill-fast prototype for #392708: #393534's call model + storage-selected 5-minute segments.

The complete process is #393534's generator (exogenous Cox calls with a hidden level, co-evoked clusters,
linear Hawkes responses). The recorder keeps a segment [k*SEG, (k+1)*SEG) only if it contains at least
KMIN calls (any species, any cause); every other segment is overwritten. Discarded calls still evoke
responses. Truth: the generating A, its spectral radius, and the realised response share among STORED calls.

usage: python sim.py OUT_DIR NAME [--offset K] [--seg SECONDS] [--keep SHARE]
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tasks" / "task-393534" / "tests"))
import generate_data as g93  # noqa: E402

SEG = 300.0

BASE = g93.SPECS
PROTO = {
    # p1: #393534 hidden_1 with doubled base rates
    "p1": dict(BASE["hidden/dataset_1"], seed=920801, m=[.0030, .0028, .0032], kmin=None, keep=0.45),
    # p2: #393534 hidden_2 (strong diagonal, rho 0.58), weaker level
    "p2": dict(BASE["hidden/dataset_2"], seed=920802, m=[.0020, .0022, .0020],
               level=dict(form="logou", sd=.40, tau=3000), kmin=None, keep=0.40),
    # p3: #393534 hidden_6 (cyclic), weak level, keep 35 %
    "p3": dict(BASE["hidden/dataset_6"], seed=920803, m=[.0032, .0032, .0032],
               level=dict(form="semimarkov", sd=.35, tau=3600), kmin=None, keep=0.35),
}


def storage(times, kmin):
    nseg = int(round(g93.T_END / SEG))
    seg = np.minimum((times / SEG).astype(np.int64), nseg - 1)
    cnt = np.bincount(seg, minlength=nseg)
    keep = cnt >= kmin
    return seg, cnt, keep


def run(name, out, offset=0, seg_len=None, keep_share=None):
    global SEG
    if seg_len:
        SEG = seg_len
    spec = dict(PROTO[name])
    if keep_share:
        spec["keep"] = keep_share
    rng = np.random.default_rng(spec["seed"] + 1000 * offset)
    times, species, cause = g93.simulate(spec, rng)
    nseg = int(round(g93.T_END / SEG))
    seg = np.minimum((times / SEG).astype(np.int64), nseg - 1)
    cnt = np.bincount(seg, minlength=nseg)
    kmin = spec["kmin"]
    if kmin is None:   # smallest threshold keeping at most the target share of segments
        kmin = int(min(k for k in range(1, 200) if (cnt >= k).mean() <= spec["keep"]))
    keep = cnt >= kmin
    st = keep[seg]
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    with open(out / "calls.csv", "w", newline="\n") as fh:
        fh.write("time,species\n")
        for t, r in zip(times[st], species[st]):
            fh.write(f"{t:.3f},{r}\n")
    with open(out / "segments.csv", "w", newline="\n") as fh:
        fh.write("start,end\n")
        for k in np.flatnonzero(keep):
            fh.write(f"{k * SEG:.3f},{(k + 1) * SEG:.3f}\n")
    with open(out / "storage.csv", "w", newline="\n") as fh:
        fh.write("record_start,record_end,segment_length,min_calls\n")
        fh.write(f"0.000,{g93.T_END:.3f},{SEG:.3f},{kmin}\n")
    A = np.asarray(spec["A"], float)
    sp, ca = species[st], cause[st]
    rec = dict(name=name, offset=offset, kmin=kmin, keep_share=float(keep.mean()),
               n_all=int(len(times)), n_stored=int(st.sum()),
               A=A.tolist(), rho=float(max(abs(np.linalg.eigvals(A)))),
               f=[float((ca[sp == i] == 2).mean()) for i in range(3)],
               f_all=[float((cause[species == i] == 2).mean()) for i in range(3)],
               coev_stored=[float((ca[sp == i] == 1).mean()) for i in range(3)],
               mean_cnt=float(cnt.mean()))
    with open(out / "truth.json", "w", newline="\n") as fh:
        json.dump(rec, fh, indent=1)
    print(json.dumps(rec))
    return rec


if __name__ == "__main__":
    a = sys.argv[1:]
    opt = {}
    for key, typ in (("--offset", int), ("--seg", float), ("--keep", float)):
        if key in a:
            k = a.index(key); opt[key] = typ(a[k + 1]); del a[k:k + 2]
    run(a[1], a[0], opt.get("--offset", 0), opt.get("--seg"), opt.get("--keep"))
