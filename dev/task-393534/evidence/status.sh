#!/bin/bash
echo "procs:"; pgrep -af "stream_[ab].sh|run_control[s].py|build_imag[e].sh|docker buil[d]" | cut -c1-150
echo "containers:"; docker ps --format '{{.ID}} {{.Image}} {{.Status}}'
free -m | head -2
