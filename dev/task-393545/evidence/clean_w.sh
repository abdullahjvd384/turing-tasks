#!/bin/bash
# remove root-owned leftovers of earlier verifier runs (as root, through the verifier image)
export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v '^/mnt/c' | paste -sd:)
docker run --rm -v "$HOME/synapse393545-final:/w" synapse393545-verifier:local bash -c 'rm -rf /w/* && ls -la /w | wc -l'
docker run --rm -v "$HOME/synapse393545-controls:/c" synapse393545-verifier:local bash -c 'rm -rf /c/* ; true'
