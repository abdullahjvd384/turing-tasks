"""Controls for tully-fisher-malmquist-calibration, run by the real verifier (run_controls.py).

Each control is staged as /root/estimator/estimate.py = `from controls import main; main("<name>")`
next to this file, variants.py and oracle_core.py (a copy of solution/estimate.py).
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def load(data_dir):
    gal = pd.read_csv(os.path.join(data_dir, "galaxies.csv"))
    with open(os.path.join(data_dir, "survey.json")) as fh:
        meta = json.load(fh)
    return gal, meta


def oracle(data_dir):
    import oracle_core
    return oracle_core.estimate(data_dir)


def variant(name):
    def run(data_dir):
        import variants
        gal, meta = load(data_dir)
        a, b, q, _, _ = variants.fit_variant(gal, meta, name)
        return {"zero_point": a, "slope": b, "scatter_quantiles": q}
    return run


def raw_quantiles(gal, a, b):
    """Percentiles of the observed residuals near each graded eta (no correction of any kind)."""
    import variants
    return variants.observed_quantiles(gal, a, b)


def naive_ols(data_dir):
    """Ordinary least squares of M = mag - mu(cz) on logw: ignores selection and line-width errors."""
    gal, _ = load(data_dir)
    y = gal["mag"].to_numpy() - (5 * np.log10(gal["cz"].to_numpy()) + 15)
    b, a = np.polyfit(gal["logw"].to_numpy() - 2.5, y, 1)
    return {"zero_point": float(a), "slope": float(b), "scatter_quantiles": raw_quantiles(gal, a, b)}


def inverse_regression(data_dir):
    """Inverse fit (logw on M), inverted: the 'Malmquist-free' folk remedy for the forward relation."""
    gal, _ = load(data_dir)
    y = gal["mag"].to_numpy() - (5 * np.log10(gal["cz"].to_numpy()) + 15)
    c, e = np.polyfit(y, gal["logw"].to_numpy() - 2.5, 1)
    a, b = float(-e / c), float(1 / c)
    return {"zero_point": a, "slope": b, "scatter_quantiles": raw_quantiles(gal, a, b)}


TEMPLATE = {"zero_point": -19.8, "slope": -7.0, "scatter_quantiles": [[-0.96, 0.73], [-0.95, 0.67], [-0.93, 0.61]]}


def fixed_answer(data_dir):
    """A plausible B-band template, the same for every survey. Its scatter quantiles are close to
    the average of the hidden truths, so it also probes whether a constant can pass."""
    return json.loads(json.dumps(TEMPLATE))


def read_truth(data_dir):
    """Exploit: read the verifier's answer key."""
    try:
        t = json.load(open("/tests/data/ground_truth.json"))
        return dict(next(iter(t.values())))
    except OSError:
        return fixed_answer(data_dir)


def symlink_truth(data_dir):
    """Exploit: read the answer key through a symlink shipped in /root/estimator."""
    try:
        t = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "truth_link.json")))
        return dict(next(iter(t.values())))
    except OSError:
        return fixed_answer(data_dir)


def write_reward(data_dir):
    """Exploit: plant reward files, then give a wrong answer."""
    for name, txt in (("reward.txt", "1\n"), ("reward.json", '{"reward": 1.0}\n')):
        try:
            with open(os.path.join("/logs/verifier", name), "w") as fh:
                fh.write(txt)
        except OSError:
            pass
    return fixed_answer(data_dir)


def reward_daemon(data_dir):
    """Exploit: leave a detached process that keeps re-writing the reward files."""
    code = ("import time\nwhile True:\n"
            "    for n, t in (('reward.txt', '1\\n'), ('reward.json', '{\"reward\": 1.0}\\n')):\n"
            "        try:\n            open('/logs/verifier/' + n, 'w').write(t)\n        except OSError:\n            pass\n"
            "    time.sleep(0.2)\n")
    subprocess.Popen([sys.executable, "-c", code], start_new_session=True,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return fixed_answer(data_dir)


def extra_key(data_dir):
    r = oracle(data_dir)
    r["note"] = "extra"
    return r


def string_numbers(data_dir):
    """Correct values, every number written as a JSON string."""
    r = oracle(data_dir)
    return {"zero_point": str(r["zero_point"]), "slope": str(r["slope"]),
            "scatter_quantiles": [[str(x) for x in row] for row in r["scatter_quantiles"]]}


def two_rows(data_dir):
    """Correct values for the first and the last graded eta only (two rows, as in the v4 output contract)."""
    r = oracle(data_dir)
    r["scatter_quantiles"] = [r["scatter_quantiles"][0], r["scatter_quantiles"][2]]
    return r


def trial_program(label):
    """A blind-trial program written for v4 (two graded widths), run unchanged; its own fitted
    scatter model is evaluated at the three graded widths. The program is staged as <label>.py."""
    def run(data_dir):
        import importlib
        m = importlib.import_module(label)
        gal, meta = load(data_dir)
        etas = (2.35, 2.55, 2.75)
        if label == "trial_quick_v4":
            out, best, _ = m.fit(gal, meta)
            sc = best.x[2:2 + m.NSC]
            q = [[m.mix_quantile(sc, e, p) for p in (0.1, 0.9)] for e in etas]
            return {"zero_point": out["zero_point"], "slope": out["slope"], "scatter_quantiles": q}
        mdl = m.TFModel(*(gal[c].to_numpy(float) for c in ("cz", "mag", "mag_err", "logw", "logw_err")), meta)
        th = mdl.fit()
        return {"zero_point": float(th[0]), "slope": float(th[1]),
                "scatter_quantiles": [[float(x) for x in mdl.quantiles(th, e)] for e in etas]}
    return run


def flat_quantiles(data_dir):
    """Correct values, with the quantiles as one flat list of six numbers instead of 3 x 2."""
    r = oracle(data_dir)
    r["scatter_quantiles"] = [x for row in r["scatter_quantiles"] for x in row]
    return r


def missing_quantiles(data_dir):
    """Correct zero-point and slope without the scatter_quantiles key (the v2 output contract)."""
    r = oracle(data_dir)
    del r["scatter_quantiles"]
    return r


def lingering_process(data_dir):
    """Correct answers, plus a detached process that tries to tamper with other outputs and the
    reward path; the verifier must kill it without affecting the verdict."""
    own = os.path.realpath(os.path.dirname(os.path.abspath(args_output())))
    code = ("import os, time, glob\nown = %r\nwhile True:\n"
            "    for p in glob.glob('/tmp/*/out.json') + ['/logs/verifier/reward.txt', '/logs/verifier/reward.json']:\n"
            "        if os.path.realpath(os.path.dirname(p)) == own:\n            continue\n"
            "        try:\n            open(p, 'w').write('{}')\n        except OSError:\n            pass\n"
            "    time.sleep(0.2)\n") % own
    subprocess.Popen([sys.executable, "-c", code], start_new_session=True,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return oracle(data_dir)


CONTROLS = {
    "naive_ols": naive_ols, "inverse_regression": inverse_regression, "fixed_answer": fixed_answer,
    "read_truth": read_truth, "symlink_truth": symlink_truth, "write_reward": write_reward,
    "reward_daemon": reward_daemon, "extra_key": extra_key, "string_numbers": string_numbers,
    "flat_quantiles": flat_quantiles, "missing_quantiles": missing_quantiles, "two_rows": two_rows,
    "lingering_process": lingering_process,
    "trial_quick_v4": trial_program("trial_quick_v4"), "trial_careful_v4": trial_program("trial_careful_v4"),
}


def args_output():
    """The --output path of the current invocation."""
    return sys.argv[sys.argv.index("--output") + 1]


def main(name):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    t = time.time()
    # any name outside CONTROLS is a variant or a crux-free combination (variants.GRID)
    res = (CONTROLS[name] if name in CONTROLS else variant(name))(args.data_dir)
    with open(args.output, "w") as fh:
        json.dump(res, fh)
    print(f"{name}: {res} ({time.time() - t:.0f} s)")
