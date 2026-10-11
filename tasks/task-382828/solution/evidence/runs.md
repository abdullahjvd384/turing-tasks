# Run records (task #382828, v2), 2026-10-11

## Harbor 0.24.0 (WSL Ubuntu 24.04, Docker Desktop)

| Run | Job | Result |
|---|---|---|
| oracle × 5 (`-k 5 -n 1`) | `2026-10-11__12-36-06` | 5/5 trials reward 1 (mean 1.000), 0 exceptions, 2 h 40 min in total |
| nop | `2026-10-11__15-36-16` | reward 0; only `reward.txt` present |

The machine was shared with another task's verifier, so Docker Desktop (2 CPUs) was oversubscribed.

Harbor's preflight runs `docker info` with a hard 10 s timeout, and an overloaded Docker Desktop
missed it twice ("Docker daemon is not running"). The runs therefore used a local `docker` shim
on `PATH`:
- it answers a bare `docker info` from a real `docker info` taken just before, which was allowed
  120 s;
- it passes every other docker command to the real binary.

The task, images and verifier are unchanged.

## Offline oracle check

| Step | Result |
|---|---|
| agent image build (`environment/`, pinned `python:3.11-slim` digest) | 168 s |
| leak search in the agent image (`solve*`, `ground_truth*`, `hidden_*`, `dev_truth*`, `generate_data*`) | none found; `/root/estimator` empty |
| `solution/solve.sh` with `--network none --cpus 2 --memory 4096m` | exit 0 in 341 s |

The dev-survey errors (estimate − truth) were:

| Survey | Zero-point | Slope |
|---|---|---|
| survey_1 | +0.000 | −0.004 |
| survey_2 | +0.004 | +0.038 |
| survey_3 | −0.013 | +0.078 |

## Generator reproducibility

`python3 generate_data.py` inside the verifier image (numpy 1.26.4, Linux) reproduces every
hidden file, `ground_truth.json` (sha256 `937565207ddfc9a02b5c8afdf649b187d7eb0a5c35e145361bfc5a31c94bb507`)
and the development data byte for byte. The files were originally written on Windows with the
same numpy version.

## Reference runtime in the verifier image (2 CPUs, 4 GB)

| Condition | Time per hidden survey |
|---|---|
| quiet machine | ≈ 120 s (oracle control, 720 s for six surveys) |
| heavily shared machine | up to ≈ 230 s |

The limit is 600 s.
