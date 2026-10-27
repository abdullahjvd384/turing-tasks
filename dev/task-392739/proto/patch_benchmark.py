"""Add the cohort-size benchmark (prevalence = incidence x duration) to the generator, the reference and the science
controls, and install the final dataset specifications. Run once from the task folder."""
import os

TASK = r"C:\Users\abdul\OneDrive\Desktop\Turing-tasks\tasks\task-392739"


def patch(path, pairs, must):
    p = os.path.join(TASK, path)
    s = open(p, encoding="utf-8").read()
    for old, new in pairs:
        assert old in s, (path, old[:60])
        s = s.replace(old, new)
    for m in must:
        assert m in s, (path, m)
    open(p, "w", encoding="utf-8", newline="\n").write(s)
    print("patched", path)


# ---------------- generator
p = os.path.join(TASK, "tests/generate_data.py")
s = open(p, encoding="utf-8").read()
if "onset_rate" in s:
    raise SystemExit("generator already patched: run the rest manually")
i = s.index("SPECS = [")
j = s.index("]\n\n\n# ---------------------------------------------------------------- exact laws")
new_specs = '''SPECS = [
    ("dataset_1", 39273901, [0.80, 0.20], [[-0.03, 0.03], [0.02, -0.02]], [0.15, 0.010], [0.010, 0.030],
     [2.0, 0.0], 0.7, 24.0, 3.0, 6000),
    ("dataset_2", 39273902, [0.60, 0.30, 0.10], [[-0.05, 0.03, 0.02], [0.02, -0.05, 0.03], [0.01, 0.03, -0.04]],
     [0.20, 0.04, 0.005], [0.005, 0.02, 0.05], [3.0, 1.5, 0.0], 0.6, 30.0, 3.0, 6000),
    ("dataset_3", 39273903, [0.30, 0.70], [[-0.03, 0.03], [0.02, -0.02]], [0.03, 0.20], [0.04, 0.01],
     [-1.0, 1.0], 0.8, 24.0, 2.0, 6000),
    ("hidden_1", 39273911, [0.80, 0.20], [[-0.02, 0.02], [0.02, -0.02]], [0.20, 0.010], [0.010, 0.030],
     [1.5, 0.0], 0.6, 36.0, 2.0, 8000),
    ("hidden_2", 39273912, [0.60, 0.30, 0.10], [[-0.04, 0.03, 0.01], [0.02, -0.05, 0.03], [0.01, 0.03, -0.04]],
     [0.20, 0.04, 0.005], [0.004, 0.015, 0.045], [2.5, 1.0, -0.5], 0.5, 36.0, 2.0, 8000),
    ("hidden_3", 39273913, [0.25, 0.75], [[-0.02, 0.02], [0.03, -0.03]], [0.03, 0.20], [0.04, 0.008],
     [0.0, 2.0], 0.9, 24.0, 2.0, 7000),
    ("hidden_4", 39273914, [0.50, 0.45, 0.05], [[-0.03, 0.02, 0.01], [0.01, -0.03, 0.02], [0.005, 0.015, -0.02]],
     [0.25, 0.05, 0.004], [0.010, 0.030, 0.060], [1.0, 2.5, 4.0], 0.7, 30.0, 3.0, 9000),
    ("hidden_5", 39273915, [0.85, 0.15], [[-0.03, 0.03], [0.02, -0.02]], [0.25, 0.008], [0.010, 0.040],
     [0.0, 1.5], 0.5, 30.0, 2.0, 8000),
    ("hidden_6", 39273916, [0.15, 0.25, 0.60], [[-0.03, 0.02, 0.01], [0.015, -0.035, 0.02], [0.01, 0.02, -0.03]],
     [0.004, 0.03, 0.15], [0.035, 0.012, 0.006], [3.5, 2.0, 0.5], 0.8, 30.0, 3.0, 8000),
'''
s = s[:i] + new_specs + s[j:]
open(p, "w", encoding="utf-8", newline="\n").write(s)
patch("tests/generate_data.py", [
    ("# sigma (marker sd), W (follow-up window, months), delta (visit interval, months), n (enrolled individuals)",
     "# sigma (marker sd), W (follow-up window, months), delta (visit interval, months), n (target mean cohort size: the onset\n"
     "# rate is r = n / m with m the mean incident progression time, and the cohort size is drawn as Poisson(r m))"),
    ("def surv_inc(t, alpha, Q, h):",
     "def mean_inc(alpha, Q, h):\n"
     '    """Mean time from onset to progression of an incident individual (no loss to follow-up): alpha (Lambda - Q)^{-1} 1."""\n'
     "    return float(alpha @ solve(np.diag(h) - Q, np.ones(len(h))))\n\n\n"
     "def surv_inc(t, alpha, Q, h):"),
    ("        rng = np.random.default_rng(seed)\n        recs = simulate_cohort(rng, n, alpha, Q, h, d, mu, sigma, W, delta)",
     "        rng = np.random.default_rng(seed)\n"
     "        m = mean_inc(alpha, Q, h)\n"
     '        rate = float(f"{n / m:.4g}")                       # onset rate (per month), given to the solver\n'
     "        n = int(rng.poisson(rate * m))                     # cohort size: Poisson(rate x mean incident duration)\n"
     "        recs = simulate_cohort(rng, n, alpha, Q, h, d, mu, sigma, W, delta)"),
    ('        design = {"follow_up_window": float(W), "visit_interval": float(delta), "levels": [float(x) for x in LEVELS]}',
     '        design = {"follow_up_window": float(W), "visit_interval": float(delta), "onset_rate": rate,\n'
     '                  "levels": [float(x) for x in LEVELS]}'),
    ('                                          "follow_up_window": float(W), "visit_interval": float(delta), "enrolled": n}}',
     '                                          "follow_up_window": float(W), "visit_interval": float(delta),\n'
     '                                          "onset_rate": rate, "mean_incident_duration": float(f"{m:.10g}"), "enrolled": n}}'),
    ("On one screening date every individual with onset before that date\nand no progression yet is enrolled (a prevalent cohort; the onset dates are unknown).",
     "On one screening date every individual with onset before that date\n"
     "and no progression yet is enrolled (a prevalent cohort; the onset dates are unknown). The onset rate r (per month) is\n"
     "given to the solver (design.json); the number of enrolled individuals is therefore Poisson with mean r m, where m is\n"
     "the mean time from onset to progression of an incident individual (prevalence = incidence x mean duration)."),
], ["onset_rate", "mean_inc", "hidden_6"])

# ---------------- reference
patch("solution/estimate.py", [
    ("def surv_inc(t, alpha, Q, h):",
     "def mean_inc(alpha, Q, h):\n    return float(alpha @ solve(np.diag(h) - Q, np.ones(len(h))))\n\n\ndef surv_inc(t, alpha, Q, h):"),
    ("    def __init__(self, tau, kind, ids, vj, yv, W, delta):\n        self.tau = np.asarray(tau, float)",
     "    def __init__(self, tau, kind, ids, vj, yv, W, delta, rate):\n"
     "        self.rate = float(rate)                                        # onset rate (per month)\n"
     "        self.tau = np.asarray(tau, float)"),
    ('    W, delta, levels = float(design["follow_up_window"]), float(design["visit_interval"]), design["levels"]',
     '    W, delta, levels = float(design["follow_up_window"]), float(design["visit_interval"]), design["levels"]\n'
     '    rate = float(design["onset_rate"])'),
    ("    return Data(tau, kind, ids, vj, mk[:, 2], W, delta), np.array(levels, float)",
     "    return Data(tau, kind, ids, vj, mk[:, 2], W, delta, rate), np.array(levels, float)"),
    ("        if np.any(like <= 0) or not np.all(np.isfinite(like)):\n            return 1e30\n        return -(np.log(like) + logscale).sum()",
     "        if np.any(like <= 0) or not np.all(np.isfinite(like)):\n            return 1e30\n"
     "        # the cohort size is Poisson with mean (onset rate) x (mean incident progression time): the\n"
     "        # prevalence = incidence x duration relation of a stationary onset stream\n"
     "        m = mean_inc(alpha, Q, h)\n"
     "        if not np.isfinite(m) or m <= 0:\n            return 1e30\n"
     "        poisson = D.n * np.log(D.rate * m) - D.rate * m\n"
     "        return -(np.log(like) + logscale).sum() - poisson"),
    ("(expected state-resolved occupation time from onset). After enrolment: progression hazard h_k, loss to follow-up",
     "(expected state-resolved occupation time from onset), and the cohort size is Poisson with mean (onset rate) x (mean incident\n"
     "progression time), the prevalence = incidence x duration relation. After enrolment: progression hazard h_k, loss to follow-up"),
    ("D(y) = diag of the marker densities and v = h (progression), d (loss to follow-up) or 1 (censored at W).",
     "D(y) = diag of the marker densities and v = h (progression), d (loss to follow-up) or 1 (censored at W); the Poisson\n"
     "log-likelihood of the cohort size given the onset rate and alpha (Lambda - Q)^{-1} 1 is added."),
], ["poisson", "rate)"])

# ---------------- science controls
patch("solution/evidence/science_controls.py", [
    ("def quantiles_inc(levels, alpha, Q, h):",
     "def mean_inc(alpha, Q, h):\n    return float(alpha @ solve(np.diag(h) - Q, np.ones(len(h))))\n\n\ndef quantiles_inc(levels, alpha, Q, h):"),
    ("    def __init__(self, tau, kind, ids, vj, yv, W, delta):\n        self.tau = np.asarray(tau, float)",
     "    def __init__(self, tau, kind, ids, vj, yv, W, delta, rate):\n        self.rate = float(rate)\n        self.tau = np.asarray(tau, float)"),
    ('    W, delta = float(design["follow_up_window"]), float(design["visit_interval"])\n    fu = np.genfromtxt',
     '    W, delta, rate = float(design["follow_up_window"]), float(design["visit_interval"]), float(design["onset_rate"])\n    fu = np.genfromtxt'),
    ("    return Data(tau, kind, ids, vj, mk[:, 2], W, delta)", "    return Data(tau, kind, ids, vj, mk[:, 2], W, delta, rate)"),
    ('def negloglik(theta, D, K, entry="tied", static=False, ignore_dropout=False, no_marker=False):\n'
     '    """entry: \'tied\' (beta from alpha by the length-bias relation), \'free\' (beta = the first K-1 logits),\n'
     '    \'stationary\' (beta = stationary law of Q)."""',
     'def negloglik(theta, D, K, entry="tied", static=False, ignore_dropout=False, no_marker=False, benchmark=None):\n'
     '    """entry: \'tied\' (beta from alpha by the length-bias relation), \'free\' (beta = the first K-1 logits),\n'
     '    \'stationary\' (beta = stationary law of Q). benchmark: None (the cohort size is not used), or the start law whose\n'
     '    mean progression time the method equates with (cohort size / onset rate): \'alpha\' (the tied onset law), \'entry\'\n'
     '    (the free entry law), \'stationary\'; the Poisson log-likelihood of the cohort size is then added."""'),
    ("    if np.any(like <= 0) or not np.all(np.isfinite(like)):\n        return 1e30\n    return -(np.log(like) + logscale).sum()",
     "    if np.any(like <= 0) or not np.all(np.isfinite(like)):\n        return 1e30\n"
     "    nll = -(np.log(like) + logscale).sum()\n"
     "    if benchmark is not None:\n"
     '        start = {"alpha": a, "entry": beta, "stationary": stationary(Q) if not static else beta}[benchmark]\n'
     "        m = mean_inc(start, Q, h)\n"
     "        if not np.isfinite(m) or m <= 0:\n            return 1e30\n"
     "        nll -= D.n * np.log(D.rate * m) - D.rate * m\n"
     "    return nll"),
    ('    r, K = fit_both(D, entry="stationary")\n', '    r, K = fit_both(D, entry="stationary", benchmark="stationary")\n'),
    ('    r, K = fit_both(D, entry="free")\n    a, Q, h, dd, mu, s = unpack(r.x, K)\n    return quantiles_inc(LEVELS, a, Q, h), {"K": K, "nll": r.fun, "entry": a.tolist()}',
     '    r, K = fit_both(D, entry="free", benchmark="entry")\n    a, Q, h, dd, mu, s = unpack(r.x, K)\n    return quantiles_inc(LEVELS, a, Q, h), {"K": K, "nll": r.fun, "entry": a.tolist()}'),
    ('    r, K = fit_both(D, entry="free", static=True)\n', '    r, K = fit_both(D, entry="free", static=True, benchmark="entry")\n'),
    ('    r, K = fit_both(D, entry="tied", ignore_dropout=True)\n', '    r, K = fit_both(D, entry="tied", ignore_dropout=True, benchmark="alpha")\n'),
    ('    r, K = fit_both(D, entry="free", ignore_dropout=True)\n', '    r, K = fit_both(D, entry="free", ignore_dropout=True, benchmark="entry")\n'),
    ("loss to follow-up, or the marker information):",
     "loss to follow-up, or the marker information). Each method that has a start law of its own uses the cohort-size\n"
     "benchmark consistently with its own reading of the cohort (the Poisson term with the mean progression time of that\n"
     "start law); free_entry_stationary, marker_free and residual_weibull have no consistent way to use it and do not:"),
], ['benchmark="entry"', 'benchmark="alpha"', 'benchmark="stationary"'])
print("all patched")
