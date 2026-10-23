#!/bin/bash
for f in $(ls -t /tmp/tmp.*/out.txt | head -4); do
  echo "== $(ls $(dirname $f)/est | tr '\n' ' ')"
  grep -E "^E +AssertionError|abs error" $f | grep -oE "hidden_[0-9]: [a-z0-9]+ [-0-9.]+ d, abs error [0-9.]+ > [0-9.]+" | sort -u
done
