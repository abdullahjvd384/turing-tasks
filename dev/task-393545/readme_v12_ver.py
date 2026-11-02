"""README v1.2.0: Tolerances and Identifiability paragraphs (edge-set numbers and shipped-file errors filled later)."""
from pathlib import Path

p = Path("tasks/task-393545/README.md")
s = p.read_text(encoding="utf-8")
bs = chr(92)
a = s.index("**Tolerances.**"); b = s.index("**Validation runs**")
tol = ("**Tolerances.** `TOL_A = 0.075`, `TOL_RHO = 0.065`, `TOL_F = 0.015`. Rule: the smallest multiple of 0.005 at least\n"
       "1.25 times the worst absolute error of the correct methods over 30 fits: the reference and the structurally\n"
       "independent comparator on the six shipped hidden files and on a fresh realisation of each hidden specification\n"
       "(seed + 1000), and the AR-level variant on the shipped files. Worst errors 0.0592 (matrix entry, reference, fresh\n"
       "hidden_4, rho(A) = 1.25), 0.0491 (spectral radius, reference, fresh hidden_1), 0.0106 (fraction, comparator,\n"
       "fresh hidden_5): 1.25 x 0.0592 = 0.0740 -> 0.075, 1.25 x 0.0491 = 0.0614 -> 0.065, 1.25 x 0.0106 = 0.0133 -> 0.015.\n"
       "REFSHIP_TBD (`solution/evidence/calibration_table.txt`).\n\n")
ident = ("**Identifiability.** The stated class: linear summation of evoked input with the alpha-function filter of the\n"
         "stated ranges ($ 2 " + bs + "le d_j " + bs + "le 4 $ ms latency, $ 1.5 " + bs + "le " + bs + "tau_j " + bs + "le 6 $ ms, zero outside $ [d_j, 100] $ ms), multiplied by the stated\n"
         "excitability (0 for 2 ms after a neuron's own spike, linear to 1 at 5 ms); a presynaptic efficacy that is a\n"
         "deterministic function of the firing neuron's own earlier spikes in the block, equal to 1 after 500 ms of silence,\n"
         "never raised by an extra earlier spike and non-decreasing between spikes; a background of a block-repeating\n"
         "quadratic shape (10-s max/min at most 1.5; generated at most 1.397) times an exogenous excitability level with one\n"
         "law per dataset, independent between neurons and blocks, standard deviation at most 0.9 times its mean (generated\n"
         "at most 0.80), with $ " + bs + "operatorname{corr}(L(t), L(t+u)) " + bs + "ge 1 - u/420 $ (Markov jump regimes of mean 450-1100 ms, and\n"
         "log-Ornstein-Uhlenbeck levels of correlation time 1200 / 1500 ms on hidden_3 and hidden_5, satisfy it for every u;\n"
         "`facts.txt`). Four facts separate the mechanisms. (i) The 500-ms rule anchors the scale of $ A $: a spike whose\n"
         "neuron was silent for 500 ms has efficacy exactly 1, and these are 21-32 % of each neuron's recorded spikes on\n"
         "every hidden file (1,585-1,861 per neuron), so $ A[:, j] $ is the evoked output of those spikes; without the rule\n"
         "only $ A " + bs + "bar e $ would be identified. (ii) Every other efficacy multiplies a whole column (presynaptic, the same\n"
         "for all targets), so it is estimated from the evoked output of spikes with the same history class, against the\n"
         "anchored column. (iii) Refractoriness is a known function of each neuron's own recorded history (except after\n"
         "spikes hidden in artifacts): it removes the evoked mass that falls into the target's recovery window, which the\n"
         "compensator accounts for exactly, and it cannot mimic coupling because it only lowers intensities. (iv) Beyond\n"
         "100 ms spikes are correlated only through multi-generation cascades and the level; the level is independent\n"
         "between neurons and cannot decorrelate faster than $ u/420 $, so it cannot reproduce the filter's millisecond-scale\n"
         "excess. Class-edge attack (`edge_specs.py`, `edge_stress.txt`): edge_1 has the deepest, slowest depression (U up to\n"
         "0.9, recovery 470-499 ms, efficacy 1 only just after 500 ms of silence), latency and time constant at both bounds,\n"
         "self-coupling at its 0.8 bound, the level correlation at the bound and rho(A) = 1.17; edge_2 has an efficacy form\n"
         "the generator never uses (only the latest spike matters), a feed-forward $ A $ with zeros, latency and time\n"
         "constant at both bounds and the level at the bound. EDGE_TBD Approximation in the reported matrix: entries below\n"
         "0.01 are reported as 0 (all estimators but GPT-6's smoother); EM keeps every entry positive, and in a non-normal\n"
         "(feed-forward) matrix spurious reverse entries of 0.003 lift the spectral radius by about 0.03 (measured on a v1.0\n"
         "edge set: +0.056 without the rule, +0.023 with it).\n\n")
s = s[:a] + tol + ident + s[b:]
p.write_text(s, encoding="utf-8", newline="\n")
print("verification paragraphs rewritten")
