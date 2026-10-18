#!/bin/bash
S=/c/Users/abdul/.calib_tmp/xi382828/run_p10.sh
bash $S s2d s2d 0 2 40000 oracle4
bash $S s3 s3 0 2 40000 oracle4,indep2_geo,indep2_sm
bash $S s0 s0 0 2 40000 oracle4,indep2_geo
bash $S s2d s2d 2 3 40000 oracle4
