#!/bin/bash
# session 4 (office PC): stopped items of session 3, queue 1 of 2
S=/c/Users/abdul/OneDrive/Desktop/TB-tasks/dev/task-382828/prototype/run_p10.sh
bash $S hmm s2d 0 2 40000 hmm_free
bash $S s3 s3 0 1 40000 oracle4,indep2_geo,indep2_sm,hmm_free
bash $S s2d s2d 1 3 40000 oracle4
