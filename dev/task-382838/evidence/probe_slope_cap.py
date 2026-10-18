"""Post-eval AR (Task Clarity) check: does capping the log-intensity slope at +0.15 per day (GPT-6's reading
of the growth sentence) by itself make the reference fail a hidden file?  Fits the reference unchanged and
with a hinge penalty that forces every knot-to-knot slope of log lam to be at most CAP per day.
usage: python probe_slope_cap.py <hidden_k> [...]"""
import importlib.util, json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
TASK = ROOT / "tasks/task-382838"
GT = json.loads((TASK / "tests/data/ground_truth.json").read_text())
CAP, W = 0.15, 1e5


def load_ref(cap):
    src = (TASK / "solution/estimate.py").read_text(encoding="utf-8")
    if cap:
        old = """    def pen_h(beta):
        r = D2 @ beta
        return PEN_H * r @ r, 2.0 * PEN_H * D2.T @ r
"""
        new = f"""    gap = top_t / (nk - 1)
    D1 = np.diff(np.eye(nb + 1), 1, axis=0)[:, 1:]          # slopes of [0, beta] between knots

    def pen_h(beta):
        r = D2 @ beta
        e = np.maximum(D1 @ beta / gap - {CAP}, 0.0)         # slope above the cap
        return PEN_H * r @ r + {W} * e @ e, 2.0 * PEN_H * D2.T @ r + 2.0 * {W} * D1.T @ e / gap
"""
        assert src.count(old) == 1
        src = src.replace(old, new)
    spec = importlib.util.spec_from_loader("ref_cap" if cap else "ref", loader=None)
    m = importlib.util.module_from_spec(spec)
    exec(compile(src, "estimate.py", "exec"), m.__dict__)
    return m


def one(job):
    name, cap = job
    R = load_ref(cap)
    d0 = TASK / "tests/data" / name
    st = json.loads((d0 / "hidden_store.json").read_text())
    T, TB = int(st["data_cutoff_day"]), int(st["last_dispatch_day"])
    raw = np.loadtxt(d0 / "hidden_reports.csv", delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
    med, q = R.fit(R.ReportList(raw[:, 1], raw[:, 2], raw[:, 3], T), TB)
    t = GT[name]
    return f"{name} {'slope cap +0.15/day' if cap else 'reference (no cap) '}: median {med - t['median']:+.3f}  q95 {q - t['q95']:+.3f}"


if __name__ == "__main__":
    with Pool(2) as pool:
        for line in pool.imap(one, [(n, c) for n in sys.argv[1:] for c in (False, True)]):
            print(line, flush=True)
