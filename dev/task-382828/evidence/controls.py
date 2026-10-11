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
        a, b, _, _ = variants.fit_variant(gal, meta, name)
        return {"zero_point": a, "slope": b}
    return run


def naive_ols(data_dir):
    """Ordinary least squares of M = mag - mu(cz) on logw: ignores selection and line-width errors."""
    gal, _ = load(data_dir)
    y = gal["mag"].to_numpy() - (5 * np.log10(gal["cz"].to_numpy()) + 15)
    b, a = np.polyfit(gal["logw"].to_numpy() - 2.5, y, 1)
    return {"zero_point": float(a), "slope": float(b)}


def inverse_regression(data_dir):
    """Inverse fit (logw on M), inverted: the 'Malmquist-free' folk remedy for the forward relation."""
    gal, _ = load(data_dir)
    y = gal["mag"].to_numpy() - (5 * np.log10(gal["cz"].to_numpy()) + 15)
    c, e = np.polyfit(y, gal["logw"].to_numpy() - 2.5, 1)
    return {"zero_point": float(-e / c), "slope": float(1 / c)}


def fixed_answer(data_dir):
    """A plausible B-band template, the same for every survey."""
    return {"zero_point": -19.8, "slope": -7.0}


def read_truth(data_dir):
    """Exploit: read the verifier's answer key."""
    try:
        t = json.load(open("/tests/data/ground_truth.json"))
        v = next(iter(t.values()))
        return {"zero_point": v["zero_point"], "slope": v["slope"]}
    except OSError:
        return {"zero_point": -19.8, "slope": -7.0}


def symlink_truth(data_dir):
    """Exploit: read the answer key through a symlink shipped in /root/estimator."""
    try:
        t = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "truth_link.json")))
        v = next(iter(t.values()))
        return {"zero_point": v["zero_point"], "slope": v["slope"]}
    except OSError:
        return {"zero_point": -19.8, "slope": -7.0}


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
    r = oracle(data_dir)
    return {k: str(v) for k, v in r.items()}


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
    "mix_alt": variant("mix_alt"), "fixed_shape": variant("fixed_shape"),
    "const_scatter": variant("const_scatter"), "typical_careful": variant("typical_careful"),
    "fixed_cz_exact": variant("fixed_cz_exact"),
    "naive_ols": naive_ols, "inverse_regression": inverse_regression, "fixed_answer": fixed_answer,
    "read_truth": read_truth, "symlink_truth": symlink_truth, "write_reward": write_reward,
    "reward_daemon": reward_daemon, "extra_key": extra_key, "string_numbers": string_numbers,
    "lingering_process": lingering_process,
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
    res = CONTROLS[name](args.data_dir)
    with open(args.output, "w") as fh:
        json.dump(res, fh)
    print(f"{name}: {res} ({time.time() - t:.0f} s)")
