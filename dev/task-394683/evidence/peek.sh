#!/bin/bash
# What the live verifier container is doing right now (root view: the current run's stderr log).
docker ps --format '{{.ID}} {{.Status}}'
for c in $(docker ps -q); do
  docker exec "$c" ps -eo pid,etimes,user,args --sort=etimes 2>/dev/null | grep -a 'predict\|pytest' | grep -av grep | cut -c1-140
  docker exec "$c" bash -c 'for f in /tmp/runlog_*/stderr.log; do echo "== $f"; grep -a "\[fit\]" "$f" | tail -3; done' 2>/dev/null
done
