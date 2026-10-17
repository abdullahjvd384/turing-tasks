# instruction.md — facts checklist (spoilage-latency-truncated-reports, #382838)

**You write `tasks/task-382838/instruction.md` yourself, in your own words** (an AI-text detector
runs on it). This file lists the facts it must contain; it is not a draft. The task is the
#382876 method in a new domain, so your own #382876 instruction is the best model for structure
and length (about one page): the mapping is city X → cold store, visitor → product lot, arrival /
departure → intake / dispatch, infection → contamination, force of infection → contamination
intensity, incubation period → latent period (contamination to spoilage), onset → spoilage day,
travel ban → recall order (dispatch stopped), study end → data cutoff. No canary line. Brief a
colleague; do not explain the statistics and do not name a method. Every fact once. Math as
`$ ... $` with a space inside each `$`; every data file with its absolute path at least once.
`python tools/make_upload.py --check 382838` lints the rules it can check.

## A. The data (inputs)

- [ ] Three development report files: `/root/data/store_1`, `/root/data/store_2`,
      `/root/data/store_3`. Each comes from one incident in which a cold store (a refrigerated
      warehouse) became contaminated; every report is a product lot that was contaminated while
      it was held in that store and later spoiled. No ground truth for them.
- [ ] Each directory: `reports.csv` (e.g. `/root/data/store_1/reports.csv`) with columns
      `report_id`, `intake`, `dispatch`, `spoilage`; and `store.json` (e.g.
      `/root/data/store_1/store.json`) with keys `data_cutoff_day` ($ T $) and `last_dispatch_day`
      ($ T_B $).
- [ ] Days are integers counted from day 0 of the incident; day $ d $ is $ [d, d+1) $. A lot's
      stay is $ [\text{intake}, \text{dispatch} + 1) $; spoilage began during day `spoilage`.
      $ 0 \le $ `intake` $ \le $ `dispatch` $ \le T_B $ and `intake` $ \le $ `spoilage` $ \le T $;
      spoilage may be before or after the dispatch.

## B. How the data arose (the facts that make the answer unique)

- [ ] Intake days and dwell times were planned without regard to the contamination and to
      whether a lot would be contaminated. How many lots came in each day changed over time and is
      not given. *(Avoid "independent of the arrivals/events": Writing quality check 6.)*
- [ ] Dispatch stopped after day $ T_B $ (a recall order); lots still in the store then were
      destroyed and are in no report file.
- [ ] While in the store, a lot's risk of contamination at a moment = the store's contamination
      intensity at that moment (not given) × a **relative risk that depends only on the position
      of that day in the stay** (how many days after the intake day and how many days before the
      dispatch day it is). The relative risk is the same for all lots of a report file; **it takes
      one common value on every day except possibly the intake day and the dispatch day (sizes and
      directions not given); on a one-day stay the two effects multiply** (auto review 2026-10-17,
      Correctness/Coverage check 2: an unrestricted profile is not covered by the suite, and interior
      effects are not estimable, `interior_probes.txt`); **it is never less than one twentieth of its
      largest value**. The risk was
      small; no lot was contaminated outside the store. *(Generator: smallest ratio 0.09.)*
- [ ] The contamination intensity starts at day 0; its growth rate (derivative of its log) stays
      between −0.1 and +0.3 per day, and any two of its values at most 7 days apart differ by at
      most 0.15 per day. **Exact bounds: never "about"/"approximately"** (Writing quality
      check 6 failed on 2026-10-17 for the hedged wording). *(Generator: −0.04 … +0.29; at most
      0.142 over 7 days.)* A lot's probability of contamination is proportional to its total risk
      over its stay (replaces the vague "the risk was small").
- [ ] Latent periods (contamination → spoilage) are independent between lots and of the
      contamination time and the stay; continuous distribution, **family not given**, never more
      than 21 days. **Its density $ f $ is unimodal, $ |f'(x)| \le 0.3 $ on $ (0, 21) $ and
      $ |f''(x)| \le 0.4 $ on $ [1, 20] $** (identifiability; same three restrictions as #382876).
      *(Generator: all unimodal, max slope 0.206, max curvature 0.246 on days 1–20.)*
- [ ] Every contaminated lot whose spoilage day is $ \le T $ is in the report file.
- **Do NOT** mention: intake-day or dispatch-day spikes or dips, loading docks, handling,
  "factors", BIC, smoothness of the relative risk, which positions matter, magnitudes, families
  that occur (Weibull, gamma, mixtures …), "condition on the stay", "uniform", the intensity vs
  the report curve, or that intake volumes cancel. Hiding the form of the relative risk is the
  difficulty (an agent's simulator encodes its own guess and its checks confirm it).

## C. The deliverable (execution contract)

- [ ] Program `/root/estimator/estimate.py` (helper files may sit in `/root/estimator/`; the whole
      directory is collected).
- [ ] Invocation: `python3 /root/estimator/estimate.py --data-dir <DIR> --output <FILE>`;
      `<DIR>` contains `reports.csv` and `store.json` in the format above.
- [ ] Output: one JSON object with exactly the keys `median` and `q95`, both JSON numbers (not
      strings), in days: the median and the 95th percentile of the latent-period distribution.
      Finite, $ 0 < $ `median` $ < $ `q95`.
- [ ] Graded on **6 hidden report files** of the same kind (same format and day convention;
      different contamination intensities, relative risks, intake volumes, dwell times and latency
      distributions); **10,000 to 12,000 reports** each, $ T $ 50–57, $ T_B $ 40–44, stays 1–21
      days. Development files: 1,300–1,800 reports.
- [ ] **One sentence with every per-run limit**: "600-second wall-clock limit, 2 CPUs, 4096 MB of
      memory and 10240 MB of disk storage" (all of `[verifier.environment]`; storage was missing on
      #382876 and failed Execution contract checks 4 and 7).
- [ ] No network, unprivileged user, empty working directory (= `$HOME`) and empty Numba cache;
      **during grading, creating any socket other than a local `AF_UNIX` or `AF_NETLINK` socket
      fails with a permission error, and so do `io_uring` and 32-bit system calls** (the verifier's
      no-network filter; every restriction must be stated).
- [ ] After each run, all of its processes are stopped and every file it created, in the working
      directory, in `/tmp` or anywhere else, is deleted before the next run (exactly as the
      verifier does it; never "nothing is retained between runs").
- [ ] A run counts only if the program exits with status 0.
- [ ] `/root/estimator/` and `--data-dir` are read-only during grading (temporary files in the
      working directory or `/tmp`).
- [ ] Only the Python 3.11 standard library plus `numpy==1.26.4`, `scipy==1.13.1`,
      `pandas==2.2.2`, `numba==0.60.0` at grading time; anything installed during development is
      not available. Do not depend on files outside `/root/estimator/` and the `--data-dir`.

## D. Scoring (metric and threshold, stated once)

- [ ] For every hidden report file: |`median` − true median| ≤ **TOL_MEDIAN** days and
      |`q95` − true 95th percentile| ≤ **TOL_Q95** days, against the true quantiles of the
      latency distribution the file was simulated from. *(Final: 0.20 / 0.40, from `tests/test_state.py`
      after calibration.)*
- [ ] Pass/fail: reward 1 only if both checks pass on all six hidden report files; no partial
      credit.

## E. Closing line (last paragraph, exactly)

```
You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
```
