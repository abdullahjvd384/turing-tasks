The verifier runs `/root/estimator/estimate.py` on six hidden datasets (root-only), one after another, as an
unprivileged user (uid 59999) with the stated limits (600 s per run, 2 CPUs, 4096 MB, 10240 MB of disk), enforced in
`tests/` (`_sandbox`, `_Limits`, `test_run_limits`). Isolation is the repository's current verifier
(`dev/shared/verifier_template/`): seccomp no-network filter (`test_graded_offline`), the package rule enforced by
the kernel (non-permitted distributions moved to a root-only directory at image build, `tests/isolate_packages.py`)
plus the import guard (`test_package_allowlist`), output used only on exit status 0, every runner process, file and
IPC object removed before and after each run, a root-only reward directory with a protected zero and atomic reward
publication. `_contract` checks exactly the keys `branching_matrix` (3 x 3), `endogenous_fraction` and
`anticipatory_fraction` (3 each), each key once, JSON numbers parsed exactly, finite, non-negative, fractions in
[0, 1] and summing to at most 1 per instrument. Then every matrix entry within `TOL_A`, the spectral radius
recomputed from the submitted matrix within `TOL_RHO`, every endogenous fraction within `TOL_F` and every
anticipatory fraction within `TOL_AF` (absolute): five test records per dataset (one CTRF record per check). Reward 1
only if every check of every file passes; per-dataset errors go to `/logs/verifier/diagnostics.json`.

**Source of the expected values.** `tests/generate_data.py` simulates in the cluster representation, so every trade
carries its decision, role and cause: `A = (I + M) B` from the generating parameters, its spectral radius, and the
realised shares of endogenous and anticipatory trades per instrument. Nothing is fitted. Inside the verifier image
`python3 /tests/generate_data.py /tmp/regen` reproduces every hidden and development file and `ground_truth.json`
byte for byte.

**Identifiability.** The stated class: linear evocation by every trade with one truncated power law per parent
instrument ($ 2 \le c_j \le 20 $ s, $ 0.4 \le \gamma_j \le 0.9 $, zero beyond 600 s); exogenous decisions with a
daily shape (largest over smallest at most 1.8 within any hour and 1.12 within any 10 minutes; generated at most
1.704 and 1.094) times an exogenous level, log-normal with one distribution at every time, independent between
instruments with one law, standard deviation at most 0.9 times its mean and
$ \operatorname{corr}(L(t), L(t+u)) \ge 1 - u/1200 $ for $ u \ge 30 $ s; bursts within 2 s after exogenous and evoked
primary trades with one count law (variance at most 10, generated at most 4.26), legs never leading; anticipatory
single trades 2-60 s before exogenous bursts only, one count law (variance at most 10, generated at most 7.04),
instruments and leads independent given the count. Five features separate the mechanisms. (i) Outside 2 s only
evocations, anticipation and the level cluster trades; the level cannot decorrelate faster than $ u/1200 $. (ii)
Inside 2 s the kernel family fixes the evocation mass from its shape beyond 2 s, so bursts are what remains, and the
burst law is shared by exogenous and evoked decisions. (iii) Evocation and anticipation both put trade pairs at lags
of 2-60 s; they differ in which decision follows. A trade evokes single decisions and bursts in the burst law's fixed
proportion, while anticipation precedes bursts only, so the excess of bursts after a trade identifies anticipation;
anticipatory trades never have legs, and evoked bursts are never anticipated. Anticipating every exogenous decision
instead (`exo`) is still accurate, so the clause that identifies the split is that evoked decisions are never
anticipated. (iv) Every trade has its decision's cause, which (i)-(iii) assign; `A` then follows by counting
endogenous trades per parent. (v) The anticipation count law and lead law are unrestricted, but the variance bound
keeps rare large counts from carrying an invisible share. @EDGE@ Attainability: three correct methods with
different level models, seeds and fraction estimators land within the tolerances on every calibration fit (@ATTAIN@).
