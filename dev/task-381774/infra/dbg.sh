export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v '^/mnt/c' | paste -sd:)
mkdir -p ~/dbg381774/est ~/dbg381774/logs; chmod 777 ~/dbg381774/logs
cp /mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-381774/infra/stage/task/solution/estimate.py ~/dbg381774/est/
docker run --rm --network none --cpus 2 --memory 4096m --memory-swap 4096m -v ~/dbg381774/est:/root/estimator:ro -v ~/dbg381774/logs:/logs/verifier unrec381774-verifier:tmp bash /tests/test.sh 2>&1 | tail -30
