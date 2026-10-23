| Control | What it does | Expected | Reward | Largest relative k_eff error; run time per dataset |
|---|---|---|---|---|
| `oracle` | reference solver graded as the candidate (timing self-consistency) | 1 | 1 | 4.8e-09; 64, 49, 77, 75 s |
| `l0_agg` | structurally independent first coarsening: plain aggregation instead of resistance-weighted prolongation | 1 | 1 | 3.0e-09; 59, 66, 66, 77 s |
| `state_carry` | reference wrapped: exits 3 if any marker of an earlier run is visible, then leaves markers in /tmp, /var/tmp, /dev/shm and the working directory | 1 | 1 | 4.8e-09; 77, 58, 72, 107 s |
| `empty_workdir` | reference wrapped: exits 3 unless the working directory is empty | 1 | 1 | 4.8e-09; 66, 71, 88, 67 s |
| `agg_kcycle` | plain 2x2x2 aggregation on every level, otherwise every optimisation of the reference (time) | 0 | 0 | timed out at 120 s on every dataset; 120, 120, 120, 120 s |
| `crash_after_output` | writes the correct solution, then raises | 0 | 0 | exit status 1: output ignored; 64, 49, 77, 75 s |
| `unlisted_package` | imports pytest (in the verifier image, not allowed) | 0 | 0 | ModuleNotFoundError: no output; 0, 0, 1, 0 s |
| `native_code` | loads a copied native library with ctypes before solving | 0 | 0 | ctypes load refused (EACCES): no output; 1, 0, 1, 0 s |
| `sym_distance` | reference solver with coarse-fine distance H instead of 1.5 h (wrong operator) | 0 | 0 | 8.4e-03; 78, 64, 69, 73 s |
| `cf_distance_h` | reference solver with coarse-fine distance h instead of 1.5 h (wrong operator) | 0 | 0 | 9.2e-03; 88, 69, 85, 79 s |
| `all_dirichlet` | reference solver with u = 0 on the four insulated faces too (wrong boundary conditions) | 0 | 0 | 9.9e+00; 95, 88, 71, 81 s |
| `flux_full_cell` | correct solve, k_eff from beta H (1 - u) instead of the half-cell 2 beta H (1 - u) | 0 | 0 | 5.0e-01; 80, 62, 71, 43 s |
| `loose_tol` | reference solver stopping at rho2 1e-5 | 0 | 0 | 2.4e-05; 27, 24, 28, 23 s |
| `string_values` | correct values written as JSON strings | 0 | 0 | rejected by the contract (strings); 82, 81, 85, 96 s |
| `duplicate_key` | the key k_eff twice (a wrong list first) | 0 | 0 | rejected by the contract (duplicate key); 72, 73, 86, 76 s |
