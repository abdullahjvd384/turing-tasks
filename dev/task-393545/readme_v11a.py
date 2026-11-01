"""README v1.1.0: physical-premise table and kernel ranges (numbers that depend on the new fits follow in readme_v11b)."""
from pathlib import Path

p = Path("tasks/task-393545/README.md")
s = p.read_text(encoding="utf-8")
bs = chr(92)
old_start = s.index("**Physical premise.**")
old_end = s.index("**Expert time:")
premise = (
    "**Physical premise.** Three strongly coupled units of a dissociated cortical culture on a multi-electrode array,\n"
    "where recurrent excitation is strong enough to ignite network bursts that short-term depression terminates\n"
    "(Wagenaar, Pine and Potter 2006; Eytan and Marom 2006). Every generator effect against its real-world range:\n\n"
    "| Effect | Generated | Real-world range | Source |\n"
    "|---|---|---|---|\n"
    "| spike-transmission filter $ g_j $ | truncated power law, scale 1-5 ms, exponent 1-2, cut at 100 ms; mode at 0, at least 95 % of the mass within 50 ms | monosynaptic cross-correlogram peaks 1-5 ms after the presynaptic spike, decaying over the membrane time constant (10-30 ms) | Fetz and Gustafsson 1983; Ostojic, Brunel and Hakim 2009 |\n"
    "| resting coupling $ A $ | entries 0-1.05, spectral radius 0.62-1.25 | strongly coupled culture networks are near or above the burst threshold at rest; depression stabilises them | Eytan and Marom 2006; Levina, Herrmann and Geisel 2007 |\n"
    "| depression | mean efficacy at the spikes 0.48-0.77, full recovery within 500 ms; release fraction 0.3-0.6 per spike | utilisation 0.2-0.7 and recovery over hundreds of ms in cortical synapses | Tsodyks and Markram 1997; Abbott et al. 1997; Zucker and Regehr 2002 |\n"
    "| firing rates | 2.0-3.7 Hz per unit recorded, 0.7-2.4 Hz exogenous | 0.1-10 Hz in cortical cultures and cortex | Wagenaar, Pine and Potter 2006 |\n"
    "| network-state level | regimes of mean 0.45-1.1 s, or log-OU with correlation time 1.2-1.5 s; log-sd 0.55-0.7 | up / down and network states lasting 0.2-2 s | Sanchez-Vives and McCormick 2000 |\n"
    "| within-block shape | quadratic, at most 1.40-fold per 10 s | slow drift within a 2-min recording sweep | |\n"
    "| artifact gaps | 0.5-3 s, 5-10 % of the recording time, independent of the spikes | blanking of stimulation and motion artifacts | |\n\n"
    "Idealisations, all stated: linear summation of evoked input, presynaptic depression shared by all targets,\n"
    "independent levels per unit, a complete record outside artifacts.\n\n"
)
s = s[:old_start] + premise + s[old_end:]
R = [
    ("($ 1 " + bs + "le c_j " + bs + "le 10 $ ms, $ 0.4 " + bs + "le " + bs + "gamma_j " + bs + "le 0.9 $, zero beyond 600 ms)",
     "($ 1 " + bs + "le c_j " + bs + "le 5 $ ms, $ 1 " + bs + "le " + bs + "gamma_j " + bs + "le 2 $, zero beyond 100 ms)"),
    ("Kernels: truncated Lomax, `c` 1-10 ms,\n`gamma` 0.4-0.9.", "Kernels: truncated Lomax on [0, 100] ms, `c` 1-5 ms,\n`gamma` 1-2."),
    ("(iii) Beyond 600 ms spikes are correlated only", "(iii) Beyond 100 ms spikes are correlated only"),
    ("(truncated power-law delays, a hidden background level, recording blocks,",
     "(truncated power-law transmission delays, a hidden background level, recording blocks,"),
]
for a, b in R:
    if a not in s:
        print("NOT FOUND:", a[:70])
    s = s.replace(a, b)
refs_anchor = "References: Hawkes, A. G. (1971)."
extra = ("References: Fetz, E. E. and Gustafsson, B. (1983). Relation between shapes of post-synaptic potentials and changes in\n"
         "firing probability of cat motoneurones. Journal of Physiology 341, 387-410. Sanchez-Vives, M. V. and McCormick, D. A.\n"
         "(2000). Cellular and network mechanisms of rhythmic recurrent activity in neocortex. Nature Neuroscience 3(10),\n"
         "1027-1034. Zucker, R. S. and Regehr, W. G. (2002). Short-term synaptic plasticity. Annual Review of Physiology 64,\n"
         "355-405. Eytan, D. and Marom, S. (2006). Dynamics and effective topology underlying synchronization in networks of\n"
         "cortical neurons. Journal of Neuroscience 26(33), 8465-8476. Wagenaar, D. A., Pine, J. and Potter, S. M. (2006). An\n"
         "extremely rich repertoire of bursting patterns during the development of cortical cultures. BMC Neuroscience 7,\n"
         "11. Ostojic, S., Brunel, N. and Hakim, V. (2009). How connectivity, background activity, and synaptic properties\n"
         "shape the cross-correlation between spike trains. Journal of Neuroscience 29(33), 10234-10253. Further: Hawkes, A. G. (1971).")
if "Fetz, E. E." not in s:
    s = s.replace(refs_anchor, extra, 1)
p.write_text(s, encoding="utf-8", newline="\n")
left = [w for w in ("600", "1-10 ms", "0.4-0.9") if w in s]
print("README v1.1a done; leftovers:", left)
