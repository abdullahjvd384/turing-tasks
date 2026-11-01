p = "tasks/task-393545/README.md"
s = open(p, encoding="utf-8").read()
R = [
("runaway activity) and the share of spikes evoked by other spikes. This task carries #381730's structure across\nfrom order flow to neuroscience (the same truncated power-law delay family, now in ms, the same hidden-level\nstatement, blocks for sessions, artifact gaps for outages) and adds one mechanism every cortical synapse has:",
 "runaway activity) and the share of spikes evoked by other spikes. The model here is the multivariate Hawkes process\nof order-flow and spike-train analysis (truncated power-law delays, a hidden background level, recording blocks,\nartifact gaps in which spikes continue unseen) with one mechanism every cortical synapse has:"),
("   #381730's own reference with the level handled exactly (`noeff`) reads rho 0.21 to 0.59 too low on the six",
 "   A linear Hawkes EM with the hidden level handled exactly (`noeff`) reads rho 0.21 to 0.59 too low on the six"),
("   of Hawkes fitting, rho < 1, is wrong here: the reference's own fit projected to rho = 0.99 (`rho_capped`) fails\n   exactly those files.",
 "   of Hawkes fitting, rho < 1, is wrong here: the reference's own fit projected to rho = 0.99 (`rho_capped`) fails\n   hidden_4 and hidden_6 (5.2 and 2.2 times the tolerance); on hidden_2 (rho(A) = 1.04) the cap stays within it."),
("3. **The depression form is not given.** Only its class is stated",
 "3. **The depression form is not given (not counted as a crux).** Only its class is stated"),
("   and 1.89 times the tolerance); they score 0, but narrowly.",
 "   and 1.89 times the tolerance); they score 0, but only narrowly, so the form alone is not claimed as a barrier:\n   an agent with a reasonable flexible depression model can get it right. The barrier is items 1, 2 and 4."),
("4. **Hidden persistent network-state level (from #381730).** The background varies with a level of unstated form\n   (Markov jump regimes of 0.45-1.5 s on four files, a log-Ornstein-Uhlenbeck level on two); dropping it",
 "4. **Hidden persistent network-state level.** The background varies with a level of unstated form\n   (Markov jump regimes of mean 0.45-0.9 s on four files, a log-Ornstein-Uhlenbeck level on two); dropping it"),
("   weakest crux, as in the siblings.", "   weakest of the three."),
("120 s (2-5 Hz per neuron), monosynaptic delays", "120 s (1.9-3.7 Hz per neuron), monosynaptic delays"),
("artifact gaps of 0.5-3 s covering 5-10 % of each block.", "artifact gaps of 0.5-3 s covering 5-10 % of the recording time."),
("`solution/estimate.py`: EM for the stated model (#381730's EM extended).", "`solution/estimate.py`: EM for the stated model."),
("lognormal Markov jump level (log-sd 0.55-0.7, mean regime 450-1500 ms).",
 "level with log-sd 0.55-0.7: lognormal Markov jump (mean regime 450-1100 ms) on seven datasets, log-Ornstein-Uhlenbeck\n(Gaussian AR(1) of log L on a 10-ms grid, correlation time 1200 / 1500 ms) on hidden_3 and hidden_5."),
("Artifacts: 0.5-3 s, 5-10 % of\nblock time, independent of the spikes.", "Artifacts: 0.5-3 s, 5-10 % of the\nrecording time, at least 1 s from block edges, independent of the spikes."),
("(Markov\njump regimes of mean 450-1500 ms, and log-Ornstein-Uhlenbeck", "(Markov\njump regimes of mean 450-1100 ms, and log-Ornstein-Uhlenbeck"),
("$ A \x08ar e $", "$ A \bar e $"),
("(iii) Outside 600 ms only the level correlates spikes, and it\ncannot decorrelate faster than $ u/420 $, so it cannot mimic the kernel's millisecond-scale excess.",
 "(iii) Beyond 600 ms spikes are correlated only through multi-generation cascades and the level;\nthe level is independent between neurons and cannot decorrelate faster than $ u/420 $, so it cannot reproduce the\nkernel's millisecond-scale excess."),
("0.023 / 0.010 / 0.018 and 0.055 / 0.022 / 0.027. edge_2 first gave rho +0.056: EM keeps every entry positive, and in a\nnon-normal (feed-forward) matrix spurious reverse entries of 0.003 lift the spectral radius by about 0.03; entries\nbelow 0.01 are therefore reported as 0 (decided before the tolerances, applied to every estimator but GPT-6's\nsmoother; no other fit moved by more than 0.0013).",
 "0.023 / 0.010 / 0.018 and 0.055 / 0.022 / 0.027. Approximation in the reported matrix: entries below 0.01 are reported\nas 0 (all estimators but GPT-6's smoother). EM keeps every entry positive, and in a non-normal (feed-forward) matrix\nspurious reverse entries of 0.003 lift the spectral radius by about 0.03 (edge_2: +0.056 without the rule, +0.023\nwith it); on the shipped and fresh files the rule moves rho by at most 0.0013."),
("differently, agree within the tolerances. 80-101 s per shipped hidden file on this laptop with three fits at once. `solution/solve.sh` installs it and runs it on the\ndevelopment data.",
 "differently, agree within the tolerances. 80-101 s per shipped hidden file on this laptop with three fits at once.\n`solution/solve.sh` installs it and runs it on the development data."),
]
for a, b in R:
    if a not in s:
        print("NOT FOUND:", repr(a[:60]))
    s = s.replace(a, b)
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("leftovers:", [w for w in ("\x08", "#381730", "sibling") if w in s])
