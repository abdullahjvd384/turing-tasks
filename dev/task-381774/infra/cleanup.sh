export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v '^/mnt/c' | paste -sd:)
docker run --rm -v $HOME:/h unrec381774-verifier:tmp bash -c 'rm -rf /h/dbg381774 /h/dbg_* /h/unrec381774-controls /h/unrec381774-infra'
ls -d ~/unrec381774* ~/dbg* 2>/dev/null; echo cleaned
