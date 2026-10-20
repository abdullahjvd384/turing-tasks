#!/bin/bash
# Kill every container whose image is a taclock-verifier build (tagged or an untagged older build).
ids=$(docker images --no-trunc -q taclock-verifier | cut -c8-19)
docker ps --format '{{.ID}} {{.Image}}' | while read cid img; do
  case "$img" in taclock-verifier*) docker kill "$cid" >/dev/null && echo "killed $cid";; esac
  for i in $ids; do [ "$img" = "$i" ] && docker kill "$cid" >/dev/null && echo "killed $cid"; done
  [ "$img" = "2d633122ecba" ] && docker kill "$cid" >/dev/null && echo "killed $cid (old build)"
done
docker ps --format '{{.Image}} {{.Status}}'
