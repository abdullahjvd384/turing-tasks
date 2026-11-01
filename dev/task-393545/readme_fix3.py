"""README numbers aligned with facts.txt after the review; stated-class sentence updated for the instruction edits."""
p = "tasks/task-393545/README.md"
s = open(p, encoding="utf-8").read()
R = [
    ("(1,300-2,200 per neuron)", "(1,344-1,805 per neuron)"),
    ("120 s (1.9-3.7 Hz per neuron)", "120 s (2.0-3.7 Hz per neuron)"),
    ("a background of a\nblock-repeating shape (10-s max/min at most 1.5; generated at most 1.397) times an exogenous level with one law per\ndataset, independent between neurons and blocks, with",
     "a background of a\nblock-repeating quadratic shape (10-s max/min at most 1.5; generated at most 1.397) times an exogenous level with one\nlaw per dataset, independent between neurons and blocks, standard deviation at most 0.9 times its mean (generated at\nmost 0.80), with"),
    ("`spikes.csv`; baselines, exploits and probes run live; `control_results.json`):",
     "`spikes.csv`; baselines, exploits and probes run live; `control_results.json`). The comparator shares the reference's\ndata handling, kernel family and EM skeleton (both maximise the stated likelihood) but differs in both latent models:\nits efficacy is log-linear in the ages and number of the neuron's earlier spikes (fitted by Newton steps), not a\nclass table, and its level is a log-Gaussian AR(1) with a full transition matrix (Baum-Welch on a 31-point grid),\nnot a Markov jump process:"),
]
for a, b in R:
    if a not in s:
        print("NOT FOUND:", a[:60])
    s = s.replace(a, b)
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("ok")
