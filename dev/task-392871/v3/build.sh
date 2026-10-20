#!/bin/bash
docker info >/dev/null 2>&1 || docker info >/dev/null 2>&1
docker build -q -t latentfail-verifier:local "$(cd "$(dirname "$0")/../../.." && pwd)/tasks/task-392871/tests" 2>&1 | tail -2
