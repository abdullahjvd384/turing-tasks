"""Generator of every dataset of force-clamp-diffusion-mfpt-extrapolation (seeded; run once, in the verifier image).

usage: python3 generate_data.py --env-out <environment/data> --tests-out <tests/data>

Model (as stated in instruction.md). The extension q in [0, 12] nm (reflecting ends) follows the Ito equation
    dq = [D(q) (F / kT - G'(q)) + D'(q)] dt + sqrt(2 D(q)) dW
at a constant force F (pN), kT = 4.11 pN nm, t in ms, where the diffusivity is a(t) D(q): a(t) is an unrecorded
stationary two-state Markov jump process taking the values 1 and lam (rate k12 from 1 to lam, k21 back), not
influenced by q or by the force. Each dataset defines its own G, D, lam, k12, k21:
    G(q)     = -log sum_m exp(-(kappa_m (q - mu_m)^2 / 2 + E_m)) + sum_b h_b exp(-(q - c_b)^2 / (2 w_b^2)) + fc q
    log D(q) = log D0 + a1 tanh((q - c1) / w1) + a2 exp(-(q - c2)^2 / (2 w2^2))
(a soft minimum of parabolic wells, optional Gaussian bumps, and a linear term fc q, so that G - fc q is the free
energy at the reference force fc kT). Each trace starts from the equilibrium density at its force; frames are
1 ms long, the camera averages q over the whole frame, and Gaussian noise of standard deviation s is added.
Simulation: Euler-Maruyama with 4000 sub-steps per frame (dt = 0.00025 ms), reflection at both ends, drift and
diffusion amplitude interpolated linearly from a table on a 0.0005 nm grid; the frame average is the trapezoid
rule over the sub-steps.

Truth (written to ground_truth.json; nothing is fitted): for each query force F, the mean first-passage time from
qs to qe (reflecting end at 0) with the substate at the start drawn from its stationary law (k21, k12) / (k12 + k21):
the coupled backward equations
    a_s D e^{U} (e^{-U} T_s')' + a_s D' T_s' + k_{s s'} (T_{s'} - T_s) = -1,   T_s(qe) = 0,  T_s'(0) = 0,
U = G - F q / kT, solved by a conservative (Scharfetter-Gummel) finite-volume scheme on NT cells of [0, qe] and
Richardson-extrapolated from NT and 2 NT cells (second order); the value recorded is log10 T(F) in ms. With
lam = 1 the scheme reproduces the closed-form integral to 1e-6 (checked when the data are generated).
"""
import argparse
import json
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from numba import njit

KT = 4.11
L = 12.0
NQ = 120001
NT = 4000            # finite-volume cells for the switching MFPT (and 2 NT for the Richardson step)
SUB = 4000
FRAMES = 20000
TRACES_PER_FORCE = 4

# One spec per dataset: wells (mu, kappa, E), bumps (c, h, w), fc (kT/nm), D profile (substate 1), lam (substate-2
# factor), tau12 / tau21 (mean holding times in substates 1 / 2, ms), noise s (nm),
# the offsets (pN) of the three trace forces and of the two query forces from fc kT, q_start, q_end, seed.
def _Dt(lo, hi, c, w):
    """log D rising (lo < hi) or falling (lo > hi) as a tanh step from lo to hi, centred at c, width w."""
    return dict(D0=float(np.sqrt(lo * hi)), a1=float(np.log(hi / lo) / 2), c1=c, w1=w)


def _Dg(base, a2, c2, w2):
    """log D = log base + a2 exp(-(q - c2)^2 / (2 w2^2)): a dip (a2 < 0) of the diffusivity."""
    return dict(D0=base, a2=a2, c2=c2, w2=w2)


_O = [-0.6, 0.0, 0.6]

SPECS = {
 "dataset_1": dict(wells=[(2.2,3.0,0.0),(6.0,2.2,1.0),(9.8,2.0,0.2)], fc=2.0, D=_Dt(0.25,1.4,6.2,0.9), lam=6.0, tau12=400.0, tau21=250.0, s=0.40, obs=_O, qry=[-2.4,2.4], qs=2.2, qe=9.8, seed=11000),
 "dataset_2": dict(wells=[(3.0,1.6,0.0),(8.6,1.8,0.0)], bumps=[(5.9,-0.8,1.0)], fc=1.9, D=_Dg(0.9,-1.1,5.6,1.0), lam=5.0, tau12=600.0, tau21=300.0, s=0.35, obs=_O, qry=[-2.5,2.2], qs=3.0, qe=8.6, seed=12000),
 "dataset_3": dict(wells=[(2.4,2.6,0.0),(6.2,2.4,0.6),(9.6,2.2,0.1)], fc=2.1, D=_Dt(1.3,0.25,6.0,0.8), lam=8.0, tau12=300.0, tau21=300.0, s=0.45, obs=_O, qry=[-2.2,2.6], qs=2.4, qe=9.6, seed=13000),
 "hidden_1": dict(wells=[(2.0,3.0,0.0),(6.0,2.0,1.2),(10.0,2.0,0.0)], fc=2.0, D=_Dt(0.3,1.5,6.0,0.8), lam=8.0, tau12=300.0, tau21=300.0, s=0.35, obs=_O, qry=[-2.5,2.5], qs=2.0, qe=10.0, seed=14000),
 "hidden_2": dict(wells=[(2.5,3.0,0.0),(6.0,2.5,1.0),(9.5,2.0,0.0)], fc=2.0, D=_Dt(0.2,1.2,6.0,0.9), lam=6.0, tau12=500.0, tau21=200.0, s=0.45, obs=_O, qry=[-2.5,2.5], qs=2.5, qe=9.5, seed=15000),
 "hidden_3": dict(wells=[(2.3,3.4,0.0),(5.6,2.4,0.8),(9.4,2.0,0.3)], fc=2.2, D=_Dt(1.4,0.25,5.8,0.9), lam=8.0, tau12=250.0, tau21=400.0, s=0.35, obs=_O, qry=[-2.4,2.4], qs=2.3, qe=9.4, seed=16000),
 "hidden_4": dict(wells=[(2.8,1.7,0.0),(8.8,1.6,0.1)], bumps=[(5.6,-2.2,1.2),(7.2,0.4,0.8)], fc=1.9, D=_Dt(0.25,1.3,6.4,1.0), lam=5.0, tau12=800.0, tau21=400.0, s=0.40, obs=_O, qry=[-2.5,2.5], qs=2.8, qe=8.8, seed=17000),
 "hidden_5": dict(wells=[(2.2,2.7,0.0),(6.6,2.0,0.2),(10.0,2.4,0.4)], fc=2.0, D=_Dg(0.9,-1.3,4.4,0.9), lam=7.0, tau12=350.0, tau21=350.0, s=0.45, obs=_O, qry=[-2.5,2.4], qs=2.2, qe=10.0, seed=18000),
 "hidden_6": dict(wells=[(2.4,2.6,0.0),(5.8,2.8,1.4),(9.2,2.2,0.0)], fc=2.1, D=_Dt(0.3,1.5,5.5,0.7), lam=6.0, tau12=200.0, tau21=500.0, s=0.30, obs=_O, qry=[-2.6,2.3], qs=2.4, qe=9.2, seed=19000),
}


def G_of(spec):
    mus = np.array([w[0] for w in spec["wells"]])
    kap = np.array([w[1] for w in spec["wells"]])
    E = np.array([w[2] for w in spec["wells"]])
    bumps = spec.get("bumps", [])
    fc = spec["fc"]

    def G(q):
        q0 = np.asarray(q, float)
        q = np.atleast_1d(q0)
        z = -(0.5 * kap[:, None] * (q[None, :] - mus[:, None]) ** 2 + E[:, None])
        zm = z.max(axis=0)
        g = -(zm + np.log(np.exp(z - zm).sum(axis=0)))
        for c, h, w in bumps:
            g = g + h * np.exp(-0.5 * ((q - c) / w) ** 2)
        return (g + fc * q).reshape(q0.shape)
    return G


def D_of(spec):
    d = spec["D"]

    def D(q):
        q = np.asarray(q, float)
        ld = np.log(d["D0"]) + d.get("a1", 0.0) * np.tanh((q - d.get("c1", 6.0)) / d.get("w1", 1.0))
        ld = ld + d.get("a2", 0.0) * np.exp(-0.5 * ((q - d.get("c2", 6.0)) / d.get("w2", 1.0)) ** 2)
        return np.exp(ld)
    return D


def mfpt(G, D, F, qs, qe, n=NQ):
    """Closed-form MFPT (ms) from qs to qe with a reflecting end at 0, no disorder (used to check mfpt_switch)."""
    x = np.linspace(0.0, L, n)
    U = G(x) - F / KT * x
    U = U - U.min()
    h = x[1] - x[0]
    inner = np.concatenate([[0.0], np.cumsum(0.5 * (np.exp(-U[1:]) + np.exp(-U[:-1])) * h)])
    y = np.exp(U) / D(x) * inner
    m = (x >= qs - 1e-12) & (x <= qe + 1e-12)
    return float(np.sum(0.5 * (y[m][1:] + y[m][:-1]) * h))


def _bern(z):
    z = np.asarray(z, float)
    out = np.empty_like(z)
    sm = np.abs(z) < 1e-6
    out[sm] = 1.0 - z[sm] / 2.0
    out[~sm] = z[~sm] / np.expm1(z[~sm])
    return out


def _mfpt_switch_fv(G, D, F, qs, qe, lam, k12, k21, n):
    """Finite-volume (Scharfetter-Gummel) solution of the coupled backward equations on n cells of [0, qe]:
    absorbing at qe (half a cell beyond the last centre is the boundary), reflecting at 0; returns the
    stationary-substate-weighted MFPT at qs (linear interpolation between cell centres)."""
    from scipy.sparse import diags, bmat, identity
    from scipy.sparse.linalg import spsolve
    h = qe / n
    x = (np.arange(n) + 0.5) * h
    xb = np.arange(1, n) * h
    U = G(x) - F / KT * x
    dU = np.diff(U)
    a = D(xb) / h ** 2
    up, dn = a * _bern(dU), a * _bern(-dU)
    # last cell: absorbing boundary at qe (distance h/2), rate to the boundary from the SG flux with D(qe)
    Ue = G(np.array([qe]))[0] - F / KT * qe
    ab = D(np.array([qe]))[0] / (h * h / 2.0) * _bern(np.array([Ue - U[-1]]))[0]
    def gen(sc):
        main = np.zeros(n)
        main[:-1] -= up
        main[1:] -= dn
        main[-1] -= ab
        return diags([sc * main, sc * up, sc * dn], [0, 1, -1], format="csr")
    I = identity(n, format="csr")
    A = bmat([[gen(1.0) - k12 * I, k12 * I], [k21 * I, gen(lam) - k21 * I]], format="csc")
    T = spsolve(A, -np.ones(2 * n))
    p1 = k21 / (k12 + k21) if (k12 + k21) > 0 else 1.0
    T1 = np.interp(qs, x, T[:n])
    T2 = np.interp(qs, x, T[n:])
    return p1 * T1 + (1.0 - p1) * T2


def mfpt_switch(G, D, F, qs, qe, lam, k12, k21, n=NT):
    """Exact MFPT with diffusivity switching: Richardson extrapolation of the second-order finite-volume solution."""
    t1 = _mfpt_switch_fv(G, D, F, qs, qe, lam, k12, k21, n)
    t2 = _mfpt_switch_fv(G, D, F, qs, qe, lam, k12, k21, 2 * n)
    return (4.0 * t2 - t1) / 3.0


def bounds(G, D, forces, qs, qe):
    """The stated restrictions, measured on a fine grid, and the highest free energy over [qs, qe] above the
    lowest at each trace force (how well the barrier regions are visited)."""
    x = np.linspace(0.0, L, 24001)
    g = G(x)
    g2 = np.gradient(np.gradient(g, x), x)[5:-5]
    d = D(x)
    dl = np.gradient(np.log(d), x)
    m = (x >= qs) & (x <= qe)
    hmax = max(float((g - F / KT * x)[m].max() - (g - F / KT * x).min()) for F in forces)
    return dict(max_abs_G2=float(np.abs(g2).max()), D_min=float(d.min()), D_max=float(d.max()),
                max_abs_dlogD=float(np.abs(dl).max()), max_barrier_kT=hmax)


@njit(cache=False)
def _simulate(nframes, sub, dt, hx, ag, bg, s, q0, lam, k12, k21, z0, seed):
    """Euler-Maruyama of the switching diffusion: in substate 2 drift and variance are multiplied by lam; the
    substate switches with probability k * dt per sub-step. Frame value = trapezoid average over the frame + noise."""
    np.random.seed(seed)
    out = np.empty(nframes)
    n = ag.shape[0]
    top = hx * (n - 1)
    q = q0
    z = z0
    sq = np.sqrt(dt)
    sl = np.sqrt(lam)
    p12 = k12 * dt
    p21 = k21 * dt
    for k in range(nframes):
        acc = 0.5 * q
        for m in range(sub):
            u = q / hx
            i = int(u)
            if i >= n - 1:
                i = n - 2
            fr = u - i
            a = ag[i] * (1 - fr) + ag[i + 1] * fr
            b = bg[i] * (1 - fr) + bg[i + 1] * fr
            if z == 1:
                a *= lam
                b *= sl
            q = q + a * dt + b * sq * np.random.randn()
            if q < 0.0:
                q = -q
            if q > top:
                q = 2 * top - q
            r = np.random.random()
            if z == 0:
                if r < p12:
                    z = 1
            else:
                if r < p21:
                    z = 0
            if m < sub - 1:
                acc += q
        acc += 0.5 * q
        out[k] = acc / sub + s * np.random.randn()
    return out


def simulate_trace(G, D, F, s, seed, lam, k12, k21):
    x = np.linspace(0.0, L, 24001)
    U = G(x) - F / KT * x
    d = D(x)
    a = -d * np.gradient(U, x) + np.gradient(d, x)
    b = np.sqrt(2 * d)
    p = np.exp(-(U - U.min()))
    p /= p.sum()
    rng = np.random.default_rng(seed)
    q0 = float(rng.choice(x, p=p))                      # equilibrium position (independent of the substate)
    z0 = 0 if rng.random() < k21 / (k12 + k21) else 1   # stationary substate
    return _simulate(FRAMES, SUB, 1.0 / SUB, x[1] - x[0], a, b, s, q0, lam, k12, k21, z0, seed)


def make(name, spec, out_dir, prefix):
    G, D = G_of(spec), D_of(spec)
    Fc = spec["fc"] * KT
    forces = [round(Fc + o, 3) for o in spec["obs"]]
    query = [round(Fc + o, 3) for o in spec["qry"]]
    os.makedirs(out_dir, exist_ok=True)
    rows = ["trace,frame,position_nm"]
    trace_force = {}
    tr = 0
    for i, F in enumerate(forces):
        for j in range(TRACES_PER_FORCE):
            tr += 1
            trace_force[str(tr)] = F
            y = simulate_trace(G, D, F, spec["s"], spec["seed"] + 100 * i + j, spec["lam"],
                               1.0 / spec["tau12"], 1.0 / spec["tau21"])
            rows.extend(f"{tr},{k + 1},{v:.3f}" for k, v in enumerate(y))
    with open(os.path.join(out_dir, prefix + "frames.csv"), "w", newline="\n") as fh:
        fh.write("\n".join(rows) + "\n")
    setup = {"frame_interval_ms": 1.0, "kT_pN_nm": KT, "noise_sd_nm": spec["s"], "trace_force_pN": trace_force}
    with open(os.path.join(out_dir, prefix + "setup.json"), "w", newline="\n") as fh:
        json.dump(setup, fh, indent=1)
        fh.write("\n")
    q = {"q_start_nm": spec["qs"], "q_end_nm": spec["qe"], "forces_pN": query}
    with open(os.path.join(out_dir, prefix + "query.json"), "w", newline="\n") as fh:
        json.dump(q, fh, indent=1)
        fh.write("\n")
    k12, k21 = 1.0 / spec["tau12"], 1.0 / spec["tau21"]
    T = lambda F: mfpt_switch(G, D, F, spec["qs"], spec["qe"], spec["lam"], k12, k21)
    truth = {f"log10_mfpt_{k + 1}": float(np.log10(T(F))) for k, F in enumerate(query)}
    # check of the finite-volume solver against the closed form (no disorder)
    chk = max(abs(np.log10(mfpt_switch(G, D, F, spec["qs"], spec["qe"], 1.0, k12, k21) /
                           mfpt(G, D, F, spec["qs"], spec["qe"]))) for F in query)
    assert chk < 1e-5, f"{name}: switching solver vs closed form {chk}"
    facts = dict(bounds(G, D, forces, spec["qs"], spec["qe"]),
                 log10_mfpt_recorded=[float(np.log10(T(F))) for F in forces],
                 lam=spec["lam"], tau12_ms=spec["tau12"], tau21_ms=spec["tau21"], solver_check=chk)
    return truth, facts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env-out", required=True)
    ap.add_argument("--tests-out", required=True)
    ap.add_argument("--facts", default=None)
    args = ap.parse_args()
    truth_all, facts_all = {}, {}
    for name, spec in SPECS.items():
        if name.startswith("dataset_"):
            t, f = make(name, spec, os.path.join(args.env_out, name), "")
        else:
            t, f = make(name, spec, os.path.join(args.tests_out, name), "hidden_")
            truth_all[name] = t
        facts_all[name] = dict(f, truth=t)
        print(name, json.dumps(t), flush=True)
    with open(os.path.join(args.tests_out, "ground_truth.json"), "w", newline="\n") as fh:
        json.dump(truth_all, fh, indent=1, sort_keys=True)
        fh.write("\n")
    if args.facts:
        with open(args.facts, "w", newline="\n") as fh:
            json.dump(facts_all, fh, indent=1)
            fh.write("\n")


if __name__ == "__main__":
    main()
