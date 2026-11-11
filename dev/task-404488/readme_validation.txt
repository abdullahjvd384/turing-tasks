**Validation runs** (final version, `solution/evidence/final_validation.txt`). Offline oracle run: the agent image
(`docker run --network none`, 2 CPUs, 4096 MB) runs `solution/solve.sh`, which installs `estimate.py` (sha256
identical to `solution/estimate.py`) and runs it on the three development datasets: exit 0, 371 s for the three files
(`offline_oracle.txt`). Five verifier runs on that identical oracle artifact: reward 1 each (34 of 34 checks),
sessions of 640 to 929 s for six files with the probes (two runs in parallel), identical CTRF outcomes and
byte-identical `diagnostics.json` (sha256 24764a44cb24...; the reference uses a fixed seed). Its errors on the hidden
files: at most 0.035 (matrix entry), 0.031 (spectral radius), 0.019 (endogenous), 0.035 (abandoned), 0.50 of the
bounds at most. Two correct alternatives that differ from the oracle run LIVE in the real verifier and score 1:
`alt_a` (free 8-state MMPP level, sampled parents in the M-step, counted fractions; 496 s for six files, worst
0.047 / 0.029 / 0.017 / 0.034) and `alt_b` (deterministic 60-min smoothed level, smoothed half-hour profile, burst
cap 12; 978 s for six files, at most 163 s per file, worst 0.054 / 0.033 / 0.028 / 0.039); each keeps its own
calibration fits (`calibration_table.txt`). Both share the reference's role conditional (`ref_core.py`, a copy of
`estimate.py`: roles, liveness bookkeeping, the non-local conditional, Janossy factors) and differ in the level model,
the profile, the parent handling, the burst cap, the fraction estimator, the seed and the number of sweeps; they are
therefore not a structurally independent check of the sampler, which `gibbs_unit_test.txt` checks against brute
force instead. Reward fault probes: a test module that fails to import, the test-session backstop (shortened for the
probe), SIGTERM and SIGKILL of the verifier during the first estimator run all leave `reward.txt = 0`; the read-only
probe and the exit-path isolation check (ok, crash, missing and invalid output, timeout, CPU widening and pinning,
memory, disk, late exit, late disk) pass; regeneration inside the verifier image reproduces every hidden and
development file and `ground_truth.json` byte for byte (`fault_probes.txt`). Fresh build: both images rebuilt with
`--no-cache --pull` install the same distributions and files as the validated ones (FRESH_BUILD_RESULT).
