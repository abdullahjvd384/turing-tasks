"""Shared benchmark for the go/no-go of the spectral-radius target: 8 simulated datasets (K = 3 age groups,
4 years), stored with their truth. Everything a method may use: times, types (detected cases only), T, pi0, pi1,
the serial-interval gamma (shape 3, mean 6 d). Truth: A, rho(A), mu, level form."""
import json, numpy as np
from pathlib import Path
from sim import simulate
out = Path("bench"); out.mkdir(exist_ok=True)
specs = [  # (seed, rho target, level form, pi0, pi1)
    (11, 0.50, "switch", 0.25, 0.75), (12, 0.65, "ou", 0.30, 0.70), (13, 0.80, "switch", 0.20, 0.80),
    (14, 0.55, "ou", 0.35, 0.65), (15, 0.70, "switch", 0.25, 0.85), (16, 0.45, "ou", 0.20, 0.60),
    (17, 0.75, "ou", 0.30, 0.80), (18, 0.60, "switch", 0.25, 0.70)]
T, gs, gm = 1460.0, 3.0, 6.0
truth = {}
for seed, rho_t, form, pi0, pi1 in specs:
    rng = np.random.default_rng(seed)
    M = rng.uniform(0.2, 1.0, (3, 3)) * np.array([[1.4, 1, 0.7], [1, 1.3, 1], [0.6, 1, 1.2]])
    A = M * rho_t / max(abs(np.linalg.eigvals(M)))
    mu = rng.uniform(0.6, 1.4, 3) * (1 - rho_t) / 0.4          # keeps infection counts comparable across rho
    tim, typ, ninf = simulate(seed, A, mu, pi0, pi1, T, gs, gm, form)
    name = f"b{seed}"
    np.savez(out / f"{name}.npz", time=tim, type=typ)
    truth[name] = dict(rho=float(max(abs(np.linalg.eigvals(A)))), A=A.round(6).tolist(), mu=mu.round(6).tolist(),
                       form=form, pi0=pi0, pi1=pi1, T=T, serial_shape=gs, serial_mean=gm,
                       n_infections=int(ninf), n_detected=int(len(tim)))
    print(name, truth[name]["rho"], ninf, len(tim), flush=True)
(out / "truth.json").write_text(json.dumps(truth, indent=1))
