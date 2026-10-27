#!/bin/bash
# Wait until the Docker daemon inside WSL answers (up to ~4 minutes); print its state.
for i in $(seq 1 24); do
  out=$(MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-24.04 -- bash -c "docker info --format '{{.ServerVersion}} cpus={{.NCPU}} mem={{.MemTotal}}'" 2>&1 | tr -d '\0' | tail -1)
  case "$out" in *cpus=*) echo "DOCKER_UP $out after $((i*10)) s"; exit 0;; esac
  sleep 10
done
echo "DOCKER_DOWN: $out"; exit 1
