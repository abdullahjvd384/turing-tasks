#!/bin/bash
# Stage 1 in Docker: build the verifier image, regeneration + isolation checks, then the LIVE oracle run.
L=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-392739/evidence
bash $L/image_checks.sh > $L/logs/docker_image_checks.log 2>&1
bash $L/oracle_stream.sh > $L/logs/docker_oracle_stream.log 2>&1
echo STAGE1_DONE >> $L/logs/docker_oracle_stream.log
