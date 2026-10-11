#!/bin/bash
cd ~/hawkes-runs/jobs/2026-10-11__12-36-06 2>/dev/null || exit 1
seen=""
while true; do
  for f in $(find . -path "*verifier/reward.txt" 2>/dev/null | sort); do
    case " $seen " in *" $f "*) ;; *) echo "trial $(echo $f | cut -d/ -f2): reward $(cat $f)"; seen="$seen $f";; esac
  done
  n=$(echo $seen | wc -w); [ "$n" -ge 5 ] && { echo "all 5 oracle trials done"; break; }
  sleep 60
done
