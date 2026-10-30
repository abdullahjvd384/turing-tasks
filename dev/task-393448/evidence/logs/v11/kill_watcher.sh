#!/bin/bash
for p in $(ps -eo pid,args | grep "logs/v11/stopB_when_done.sh" | grep "task-393448" | grep -v grep | awk '{print $1}'); do echo "stopping watcher $p: $(tr '\0' ' ' < /proc/$p/cmdline)"; kill "$p"; done
