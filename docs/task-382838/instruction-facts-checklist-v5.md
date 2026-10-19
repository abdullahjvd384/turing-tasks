# instruction.md v5 — what to change in your current #382838 instruction (facts only, not a draft)

**You write the text yourself** (an AI-text detector runs on it). Start from your current
`tasks/task-382838/instruction.md` and make only these changes. Math as `$ ... $` with a space inside each
`$`; no hedges ("about", "approximately", "small"); exact numbers only. Check with
`python tools/make_upload.py --check 382838`.

## 1. Data paragraph (change)
- [ ] `reports.csv` now has five columns: `report_id`, `intake`, `dispatch`, `spoilage`, **`report`**
      (the day the spoilage report was filed).
- [ ] `store.json` now has three keys: **`first_report_day` ($ S $)**, `data_cutoff_day` ($ T $),
      `last_dispatch_day` ($ T_B $).
- [ ] Recorded values satisfy $ 0 \le \text{intake} \le \text{dispatch} \le T_B $,
      $ \text{intake} \le \text{spoilage} \le \text{report} $ and $ S \le \text{report} \le T $
      (replace the old "$ \text{spoilage} \le T $"). Spoilage can be before or after dispatch.

## 2. New paragraph: reporting routes (add)
- [ ] A report is filed a whole number of days after the spoilage day; the delay
      `report` − `spoilage` is between 0 and 14 days.
- [ ] If spoilage began on or before the lot's dispatch day, the report was filed by the store's staff;
      otherwise by the customer who received the lot.
- [ ] Each of the two routes has its own delay distribution, not given; the two may differ from each
      other and between report files. Given the route, delays are independent across lots and
      independent of contamination, latent period and length of stay.

## 3. New paragraph: reporting window (replaces "Every contaminated lot with a spoilage day at or before $ T $ appears in the report file")
- [ ] The report file contains a contaminated lot if and only if its report day is between $ S $ and
      $ T $ inclusive. Lots whose report was filed before $ S $, or would be filed after $ T $, are
      missing (even when their spoilage day is between $ S $ and $ T $).

## 4. Keep as they are now
- [ ] Growth sentence in the math form (already fixed): $ r(t) $ between $ -0.1 $ and $ +0.3 $ per day,
      $ |r(t) - r(s)| \le 0.15 $ whenever $ |t - s| \le 7 $ days.
- [ ] Density: unimodal, **$ |f'(x)| \le 0.3 $ on $ (0,21) $ and $ |f''(x)| \le 0.4 $ on $ [1,20] $**
      (put 0.4 back; the 0.2 from yesterday's attempt is withdrawn), never more than 21 days.
- [ ] Relative-risk paragraph, intake/dispatch effects, one-twentieth floor, recall sentence: unchanged.
- [ ] Execution paragraph (600 s, 2 CPUs, 4096 MB, 10240 MB, network, reset, exit 0, read-only,
      temporary-file permission, packages): unchanged.

## 5. Evaluation paragraph (change numbers)
- [ ] Six hidden report files, **10,000–12,000 reports** each (put back; not 28,000–30,000),
      **$ S $ between 12 and 23**, $ T $ between 51 and 57, $ T_B $ between 40 and 44, stays 1–21 days;
      the files differ in contamination intensities, relative risks, intake volumes, dwell times,
      **report delays, first report days** and latent-period distributions. Development files:
      1,300–1,800 reports.
- [ ] Tolerances (final, from calibration): absolute error at most **0.20 days for `median`** and
      **0.55 days for `q95`** on every hidden file; reward 1 only if all six pass.

## Do NOT mention
How to handle the window or the routes, "double/two-sided truncation", conditioning, estimating the
delays first, that the route of a hypothetical spoilage day matters, which route is slower, which day
effects occur, their sizes, latency families, "uniform", or that intake volumes cancel.
