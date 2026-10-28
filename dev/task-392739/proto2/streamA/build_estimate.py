"""Builds tasks/task-392739/solution/estimate.py from ref_sem_flag.py (core sampler + run_auto) with a CLI."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
src = (Path(__file__).parent / "ref_sem_flag.py").read_text(encoding="utf-8")
core = src[src.index("SHAPE = 3.0"):src.index("# ------------------------------------------------------------------ driver")]
naive = src[src.index("def naive_start("):src.index("def run(")]
auto = src[src.index("def run_auto("):src.index('\n\nif __name__ == "__main__":')]

auto = auto.replace(
    "def run_auto(td, cd, imp, T, pi0, pi1, seed=0, log=None, rho0=0.5, pre=20, burn=30, block=30, tol=0.01, cap=240):",
    "def run_auto(td, cd, imp, T, pi0, pi1, seed=0, log=None, rho0=0.5, pre=20, burn=30, block=30, tol=0.01, cap=240,\n"
    "             variant=None):")
i = auto.index('    """Same sampler as run()')
j = auto.index('"""', i + 8) + 3
auto = auto[:i] + (
    '    """Stochastic EM (module docstring). variant (science controls only): \'tracing_ignored\' detects every\n'
    '    infection with one probability, matched each iteration to the detected share the current fit implies\n'
    '    (pi_symptom / (1 - rho (1 - pi_symptom) pi_trace)); \'constant_importation\' holds the level at 1."""\n'
    '    ps, ptr = pi0, pi1') + auto[j:]
old = "    Dm = np.array([[1 - pi0, 1 - pt], [pi0, pt]])\n"
assert old in auto
auto = auto.replace(old, old +
                    '    if variant == "tracing_ignored":\n'
                    '        pi0 = ps / (1.0 - 0.5 * (1.0 - ps) * ptr)\n'
                    '        Dm = np.array([[1 - pi0, 1 - pi0], [pi0, pi0]])\n', 1)
old = "        Ld, _ = ffbs(cnt, m, lvl[1], lvl[2], rng)\n        mu = mu * Ld.mean(); Ld = Ld / Ld.mean()\n"
assert old in auto
auto = auto.replace(old,
                    '        if variant != "constant_importation":\n'
                    '            Ld, _ = ffbs(cnt, m, lvl[1], lvl[2], rng)\n'
                    '            mu = mu * Ld.mean(); Ld = Ld / Ld.mean()\n'
                    '        if variant == "tracing_ignored":\n'
                    '            rcur = max(abs(np.linalg.eigvals(A)))\n'
                    '            pbar = min(0.99, ps / max(1e-6, 1.0 - rcur * (1.0 - ps) * ptr))\n'
                    '            Dm = np.array([[1 - pbar, 1 - pbar], [pbar, pbar]]); pi0 = pbar\n')

header = (Path(__file__).parent / "estimate_header.txt").read_text(encoding="utf-8")
main = '''

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--variant", choices=("tracing_ignored", "constant_importation"), default=None,
                    help=argparse.SUPPRESS)
    args = ap.parse_args()
    with open(os.path.join(args.data_dir, "surveillance.json")) as fh:
        surv = json.load(fh)
    raw = np.loadtxt(os.path.join(args.data_dir, "cases.csv"), delimiter=",", skiprows=1, ndmin=2)
    order = np.lexsort((raw[:, 1], raw[:, 0]))
    td = raw[order, 0].astype(float)
    cd = raw[order, 1].astype(np.int64)
    imp = raw[order, 2].astype(np.int64)
    _, rho, _ = run_auto(td, cd, imp, float(surv["days"]), float(surv["pi_symptom"]), float(surv["pi_trace"]),
                         seed=20261028, rho0=0.5, variant=args.variant)
    with open(args.output, "w") as fh:
        json.dump({"reproduction_number": float(rho)}, fh)


if __name__ == "__main__":
    main()
'''
out = header + core + "\n" + naive + auto + main
(ROOT / "tasks/task-392739/solution/estimate.py").write_text(out, encoding="utf-8", newline="\n")
print("written", len(out.splitlines()), "lines")
