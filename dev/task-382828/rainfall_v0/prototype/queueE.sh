#!/bin/bash
# session 4 (office PC): stopped items of session 3, queue 2 of 2
S=/c/Users/abdul/OneDrive/Desktop/TB-tasks/dev/task-382828/prototype/run_p10.sh
bash $S hmm s2 0 1 40000 hmm_free
bash $S s3 s3 1 2 40000 oracle4,indep2_geo,indep2_sm,hmm_free
bash $S s0 s0 0 2 40000 oracle4,indep2_geo
