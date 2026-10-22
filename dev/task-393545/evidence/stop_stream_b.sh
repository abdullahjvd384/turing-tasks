#!/bin/bash
# Stop Docker control stream a (run_controls with the "oracle pooled ..." list) and the container it started.
pid=$(pgrep -f "run_controls.py .* comparator viterbi hmm" | head -1)
[ -n "$pid" ] && kill "$pid" && echo "killed stream a ($pid)"
sleep 2
for c in $(docker ps -q); do
  m=$(docker inspect -f '{{range .Mounts}}{{.Source}} {{end}}' "$c")
  case "$m" in
    *"/viterbi "*|*"/hmm "*|*"/duplicate_key "*) docker rm -f "$c" > /dev/null && echo "removed container $c ($m)";;
    *) echo "kept container $c ($m)";;
  esac
done
pgrep -af run_controls | cut -c1-90
