"""Instruction edits after the pre-upload review (2026-11-01); each listed in PROJECT_LOG section 6."""
p = "tasks/task-393545/instruction.md"
s = open(p, encoding="utf-8").read()
R = [
    ("rejected parts of the recording that lie inside blocks and last between 0.5 and 3 seconds each.",
     "rejected parts of the recording that lie inside blocks, at least 1 second from the block start and end, and last between 0.5 and 3 seconds each."),
    ("So $ A[i][j] $ is the expected number", "Here $ A[i][j] $ is the expected number"),
    ("The shape $ s_i $ is the same function of the time since the block start in every block; it may differ by neuron and dataset, and within any 10-second period its largest value is at most 1.5 times its smallest.",
     "The shape $ s_i $ is a quadratic function of the time since the block start, the same in every block; it may differ by neuron and dataset, and within any 10-second period its largest value is at most 1.5 times its smallest."),
    ("and that law does not change over a block. For any two times",
     "and that law does not change over a block. The standard deviation of $ L_i(t) $ is at most 0.9 times its mean, and for any two times"),
    ("$, $ \\operatorname{corr}(L_i(t), L_i(t+u)) \\ge 1 - u/420 $.",
     "$, $ \\operatorname{corr}(L_i(t), L_i(t+u)) \\ge 1 - u/420 $."),
    ("Spikes inside artifact segments change the efficacy of their neuron and evoke spikes like every other spike. The artifact segments are independent of the spikes and of the levels.",
     "The artifact segments are independent of the spikes and of the levels."),
]
for a, b in R:
    if a not in s:
        print("NOT FOUND:", a[:70])
    s = s.replace(a, b)
s = s.replace("The standard deviation of $ L_i(t) $ is at most 0.9 times its mean, and for any two times $ t $ and $ t + u $ of one block with $ u \\ge 0 $ ms, ",
              "The standard deviation of $ L_i(t) $ is at most 0.9 times its mean, and for any two times $ t $ and $ t + u $ of one block with $ u \\ge 0 $ ms, ")
open(p, "w", encoding="utf-8", newline="\n").write(s)
print(s[s.index("The background term"):s.index("The artifact segments")])
