# instruction.md — facts checklist (malware-dormancy-doubly-truncated-tickets, #392870)

**You write `tasks/task-392870/instruction.md` yourself, in your own words** (an AI-text detector runs
on it). This lists the facts it must contain; it is not a draft. Your #382838 instruction is the best
model (same structure, about one page): store → guest network, lot → device, intake / dispatch →
connect / disconnect, contamination → infection, latent period → dormancy period, spoilage day →
activation day, recall → network shutdown, data cutoff → export day, **plus the new ticket facts
(section B, last items)**. No canary line. Do not explain the statistics or name a method. Every fact
once. Math as `$ ... $` with a space inside each `$` (never in code spans); every data file with its
absolute path at least once. **No hedges** ("approximately", "about N", "small", "low",
"occasional"): exact bounds only. `python tools/make_upload.py --check 392870` lints all of this.

## A. The data (inputs)

- [ ] Three development ticket files: `/root/data/site_1`, `/root/data/site_2`, `/root/data/site_3`.
      Each comes from one incident in which a guest network (a venue's public Wi-Fi) was compromised;
      every exported device was infected by malware while connected to that network. No ground truth.
- [ ] Each directory: `tickets.csv` (e.g. `/root/data/site_1/tickets.csv`) with columns `device_id`,
      `connect`, `disconnect`, `activation`, `ticket`; and `network.json` (e.g.
      `/root/data/site_1/network.json`) with keys `export_day` ($ T $) and `last_disconnect_day`
      ($ T_B $).
- [ ] Days are integers counted from day 0 of the incident; day $ d $ is $ [d, d+1) $. A device's stay
      is $ [\text{connect}, \text{disconnect} + 1) $; the malware first activated during day
      `activation`; the incident ticket was filed on day `ticket`.
      $ 0 \le $ `connect` $ \le $ `disconnect` $ \le T_B $, `connect` $ \le $ `activation`
      $ \le $ `ticket` $ \le T $; activation may be before or after the disconnection.

## B. How the data arose (the facts that make the answer unique)

- [ ] Connection days and stay lengths were planned without regard to the attack and to whether a
      device would be infected. How many devices connected each day changed over time and is not
      given. *(Avoid "independent of the arrivals/events".)*
- [ ] Disconnections stopped after day $ T_B $ (the network was shut down); devices still connected
      then were reimaged on site and are in no ticket file.
- [ ] While connected, a device's infection risk at a moment = the network's attack intensity at that
      moment (not given) × a relative risk shared by all devices of a ticket file. **The relative risk
      takes one common value on every day of a stay except possibly the connect day and the disconnect
      day, whose own values are unknown; on a one-day stay the two effects multiply. It is never less
      than one twentieth of its largest value.** A device's probability of infection is proportional
      to its total risk over its stay; no device was infected outside the network.
      *(Generator: smallest ratio 0.09.)*
- [ ] The attack intensity starts at day 0; its log-growth rate stays between −0.1 and +0.3 per day,
      and any two of its values at most seven days apart differ by at most 0.15 per day.
      *(Generator: −0.04 … +0.29; largest 7-day change 0.142.)*
- [ ] Dormancy periods (infection → activation) are independent between devices and of the infection
      time and the stay; continuous distribution, **family not given**, never more than 21 days.
      **Its density $ f(x) $ (per day, for a dormancy of $ x $ days) is unimodal, satisfies
      $ |f'(x)| \le 0.3 $ on $ (0, 21) $ and $ |f''(x)| \le 0.4 $ on $ [1, 20] $.**
      *(Generator: all unimodal; max slope 0.206, max curvature 0.246 on days 1–20.)*
- [ ] **New:** the ticket is filed a whole number of days after the activation day: the ticket delay
      `ticket` − `activation` is between 0 and 14 days.
- [ ] **v2 (2026-10-18): two reporting routes.** If the malware activated on or before the device's
      disconnection day, the ticket was raised by the venue's network monitoring; otherwise by the
      device's owner. **Each route has its own delay distribution, not given**; the two may differ
      from each other and between ticket files. Given the route, delays are independent between
      devices and of infection, dormancy and stay.
- [ ] **New: a device appears in the ticket file if and only if its ticket day is at or before
      $ T $** (an infected device whose ticket would be filed after $ T $ is missing, even if its
      activation day is at or before $ T $).
- **Do NOT** mention: how to handle the export rule, "double truncation", conditioning, estimating the
  ticket delays first, that the route of an unobserved (hypothetical) activation day matters, which
  route is slower, which day effects occur in the data, their sizes, families (Weibull, gamma,
  mixtures …), "uniform", the intensity vs the ticket curve, or that connection volumes cancel.

## C. The deliverable (execution contract)

- [ ] Program `/root/estimator/estimate.py` (helper files may sit in `/root/estimator/`; the whole
      directory is collected). Invocation: `python3 /root/estimator/estimate.py --data-dir <DIR>
      --output <FILE>`; `<DIR>` contains `tickets.csv` and `network.json` in the format above.
- [ ] Output: one JSON object with exactly the keys `median` and `q95`, both finite JSON numbers in
      days (the median and the 95th percentile of the dormancy distribution), $ 0 < $ `median`
      $ < $ `q95`.
- [ ] Graded on **6 hidden ticket files** of the same kind (different attack intensities, relative
      risks, connection volumes, stay lengths, ticket delays and dormancy distributions); **10,000 to
      12,000 devices** each, $ T $ between 51 and 57, $ T_B $ between 40 and 44, stays of 1–21 days.
      Development files: 1,300–1,800 devices.
- [ ] One sentence with every per-run cap: "600-second wall-clock limit, 2 CPUs, 4096 MB of memory and
      10240 MB of disk storage"; no network access; unprivileged user; the working directory (also
      `$HOME`) and the Numba cache start empty.
- [ ] During grading, creating any socket other than a local `AF_UNIX` or `AF_NETLINK` socket fails
      with a permission error, and so do `io_uring` and 32-bit system calls.
- [ ] After each run, all of its processes are stopped and every file it created, in the working
      directory, in `/tmp` or anywhere else, is deleted before the next run. A run counts only if the
      program exits with status 0.
- [ ] `/root/estimator/` and `--data-dir` are read-only during grading (temporary files in the working
      directory or `/tmp`). Only Python 3.11's standard library plus `numpy==1.26.4`, `scipy==1.13.1`,
      `pandas==2.2.2`, `numba==0.60.0`; nothing installed during development; no files outside
      `/root/estimator/` and `--data-dir`.

## D. Scoring (stated once)

- [ ] For every hidden ticket file: |`median` − true median| ≤ **0.25** (v2; was 0.20) and |`q95` − true 95th
      percentile| ≤ **TOL_Q95** days, against the dormancy distribution the file was simulated from
      *(final numbers after calibration)*. Reward 1 only if both checks pass on all six files; no
      partial credit.

## E. Closing line (last paragraph, exactly)

```
You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.
```
