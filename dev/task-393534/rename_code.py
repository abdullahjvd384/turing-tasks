"""One-off: re-tell the solution, alternatives, verifier and control programs as passive acoustic monitoring
(file names, column and output keys, docstrings). Numerical code is untouched. usage: python rename_code.py"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
T = ROOT / "tasks" / "task-393534"
E = ROOT / "dev" / "task-393534" / "evidence"


def edit(path, pairs, must=True):
    s = path.read_text(encoding="utf-8")
    for a, b in pairs:
        if a not in s:
            if must:
                raise SystemExit(f"{path.name}: not found: {a[:70]!r}")
            continue
        s = s.replace(a, b)
    path.write_text(s, encoding="utf-8", newline="\n")
    print("edited", path.relative_to(ROOT))


IO = [('"{data_dir}/trips.csv"', '"{data_dir}/calls.csv"'), ('ev["region"]', 'ev["species"]'),
      ('"propagation_matrix"', '"response_matrix"'), ('"propagated_fraction"', '"response_fraction"')]

edit(T / "solution" / "estimate.py", [
    ('''"""Reference estimator for grid-cascade-propagation.

Model (the stated one, with the unstated parts made flexible):
  * propagation: every trip of region j causes Poisson(A[i, j]) trips of region i at delays from the
    stated truncated power law g_j (c_j in [2, 20] s, gamma_j in [0.4, 0.9], support [0, 600] s);
  * weather-driven trips: Cox process L_i(t) * phi_i(hour of day), phi a 24-bin daily profile, L_i a
    hidden level modelled as a Markov jump process on a 41-point log grid (keep with probability 1 - p
    per 60-s step, otherwise redraw from a log-normal prior; p and the log-sd are estimated);
  * common-mode trips: each weather-driven trip leads a cluster of n >= 0 followers at delays in
    (0, 2] s; the count law p_n (n = 0..10), the follower-region matrix q and the delay histogram h
    (8 bins) are unrestricted and estimated.

Fit: stochastic EM. The latent label of every trip (weather-driven leader, common-mode follower of an
earlier leader within 2 s, or propagated child of an earlier trip within 600 s) is updated by a Gibbs
sweep in time order. Adding a follower to a leader with n followers multiplies the likelihood by
(n + 1) p_{n+1} / p_n * q * h (Janossy densities of the cluster), a new leader by p_0. The level paths
are sampled by forward filtering / backward sampling from the weather-driven trips. Every sweep ends''',
     '''"""Reference estimator for vocal-response-cascades.

Model (the stated one, with the unstated parts made flexible):
  * vocal responses: every call of species j evokes Poisson(A[i, j]) calls of species i at delays from the
    stated truncated power law g_j (c_j in [2, 20] s, gamma_j in [0.4, 0.9], support [0, 600] s);
  * exogenous calls: Cox process L_i(t) * phi_i(hour of day), phi a 24-bin daily profile, L_i a hidden
    activity level modelled as a Markov jump process on a 41-point log grid (keep with probability 1 - p
    per 60-s step, otherwise redraw from a log-normal prior; p and the log-sd are estimated);
  * co-evoked calls: each exogenous call leads a cluster of n >= 0 co-evoked calls ("followers") at delays
    in (0, 2] s; the count law p_n (n = 0..10), the follower-species matrix q and the delay histogram h
    (8 bins) are unrestricted and estimated.

Fit: stochastic EM. The latent label of every call (exogenous leader, co-evoked follower of an earlier
leader within 2 s, or response to an earlier call within 600 s) is updated by a Gibbs sweep in time
order. Adding a follower to a leader with n followers multiplies the likelihood by
(n + 1) p_{n+1} / p_n * q * h (Janossy densities of the cluster), a new leader by p_0. The level paths
are sampled by forward filtering / backward sampling from the exogenous calls. Every sweep ends'''),
    ("of the sweeps; the propagated fraction is the average label probability (Rao-Blackwellised).",
     "of the sweeps; the response fraction is the average label probability (Rao-Blackwellised)."),
    ('"""Sample the level path of every region from the background trips (Cox likelihood).',
     '"""Sample the level path of every species from the exogenous calls (Cox likelihood).'),
    ('"""One sweep over the trips in time order. lab: 0 background, 1 follower, 2 propagated."""',
     '"""One sweep over the calls in time order. lab: 0 exogenous leader, 1 co-evoked follower, 2 response."""'),
] + IO)

edit(T / "solution" / "evidence" / "mmpp_comparator.py", IO + [
    ("The weather level of each region", "The activity level of each species"),
    ("from the weather-driven trips of the current labelling", "from the exogenous calls of the current labelling"),
    ("The label sweep (background /\ncommon-mode follower / propagated)", "The label sweep (exogenous /\nco-evoked / response)"),
    ("isolates the model of the weather level.", "isolates the model of the activity level."),
], must=False)
edit(T / "solution" / "evidence" / "exact_variant.py", [
    ('return {"propagation_matrix":', 'return {"response_matrix":'), ('"propagated_fraction":', '"response_fraction":'),
    ("no cap on the size of a common-mode cluster", "no cap on the size of a co-evoked cluster"),
    ("the common-mode window widened", "the co-evoked window widened"),
], must=False)
edit(T / "solution" / "evidence" / "ar_level_variant.py", [
    ("of\nthe weather level:", "of\nthe activity level:"), ("Everything else (labels, common-mode\nclusters,", "Everything else (labels, co-evoked\nclusters,"),
], must=False)

# verifier
edit(T / "tests" / "test_state.py", [
    ('"""Verifier for grid-cascade-propagation.', '"""Verifier for vocal-response-cascades.'),
    ("  * propagation matrix: every entry within TOL_A (absolute)", "  * response matrix: every entry within TOL_A (absolute)"),
    ("  * propagated fraction of every region: within TOL_F (absolute)", "  * response fraction of every species: within TOL_F (absolute)"),
    ("propagated fraction 1.25 x 0.0303", "response fraction 1.25 x 0.0303"),
    ('for name in ("trips.csv", "record.csv"):', 'for name in ("calls.csv", "record.csv"):'),
    ("propagation_matrix", "response_matrix"), ("propagated_fraction", "response_fraction"),
    ("propagation ratios", "response ratios"), ("submitted propagation matrix", "submitted response matrix"),
    ("def test_propagation_matrix(", "def test_response_matrix("), ("def test_propagated_fraction(", "def test_response_fraction("),
    ("every entry of the propagation matrix is within TOL_A of the true expected number of\n    region-i trips directly caused by one region-j trip.",
     "every entry of the response matrix is within TOL_A of the true expected number of\n    species-i calls directly evoked by one species-j call."),
    ("every region's propagated fraction is within TOL_F of the realised share of\n    its recorded trips that were caused by an earlier trip.",
     "every species' response fraction is within TOL_F of the realised share of\n    its recorded calls that were evoked by an earlier call."),
], must=False)

# control / evidence programs (dev copies; shipped copies are refreshed from them)
for f in ("controls.py", "science_controls.py", "smoother_gpt.py", "run_queue.py", "collect_answers.py",
          "control_margins.py", "facts.py", "run_controls.py", "summarize_controls.py"):
    edit(E / f, [("hidden_trips.csv", "hidden_calls.csv"), ('"trips.csv"', '"calls.csv"'), ("'/trips.csv'", "'/calls.csv'"),
                 ('f"{d}/trips.csv"', 'f"{d}/calls.csv"'), ("contacts.region", "contacts.species"),
                 ("propagation_matrix", "response_matrix"), ("propagated_fraction", "response_fraction"),
                 ('"n_trips"', '"n_calls"'), ("SHA-256 of trips.csv", "SHA-256 of calls.csv"),
                 ("sha256 of trips.csv", "sha256 of calls.csv")], must=False)
