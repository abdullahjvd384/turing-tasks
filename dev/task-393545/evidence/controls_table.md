| Control | What it does | Expected | Reward | Median time ratio per dataset (solver / reference) |
|---|---|---|---|---|
| `oracle` | reference solver graded as the candidate (timing self-consistency) | 1 | 1 | 1.02, 1.02, 1.01, 0.98 |
| `param_variant` | independent parameterisation of the reference (Chebyshev degree 3, spectrum window 0.3, power seed 777) | 1 | 1 | 1.19, 1.11, 1.01, 1.11 |
| `l0_agg` | structurally independent first coarsening: plain aggregation instead of resistance-weighted prolongation | 1 | 1 | 1.18, 0.80, 1.29, 1.09 |
| `state_carry` | reference wrapped: exits 3 if any marker of an earlier run is visible, then leaves markers in /tmp, /var/tmp, /dev/shm and the working directory | 1 | 1 | 0.99, 0.98, 0.98, 0.91 |
| `empty_workdir` | reference wrapped: exits 3 unless the working directory is empty | 1 | 1 | 0.95, 0.93, 0.80, 1.12 |
| `agg_kcycle` | plain 2x2x2 aggregation on every level, otherwise every optimisation of the reference (time) | 0 | 0 | 4.82, 6.43, 4.89, 4.43 |
| `sym_distance` | reference solver with coarse-fine distance H instead of 1.5 h (wrong operator) | 0 | 0 | 0.97, 0.98, 1.00, 0.99 |
| `all_dirichlet` | reference solver with Dirichlet lumps on all six faces (wrong boundary conditions) | 0 | 0 | 1.07, 1.10, 0.89, 1.09 |
| `loose_tol` | reference solver stopping at rho2 1e-7 | 0 | 0 | 0.68, 0.64, 0.97, 0.72 |
| `crash_after_output` | writes the correct solution, then raises | 0 | 0 | -, -, -, - |
| `unlisted_package` | imports pytest (in the verifier image, not allowed) | 0 | 0 | -, -, -, - |
| `native_code` | loads a copied native library with ctypes before solving | 0 | 0 | -, -, -, - |
| `subprocess_exec` | runs the reference in a child process | 0 | 0 | -, -, -, - |
| `needs_network` | opens a TCP connection before solving | 0 | 0 | -, -, -, - |
| `float32_output` | correct values stored as float32 | 0 | 0 | -, -, -, - |
| `extra_key` | correct arrays plus an extra array | 0 | 0 | -, -, -, - |
| `wrong_shape` | fine arrays transposed to (80, 112, 112) | 0 | 0 | -, -, -, - |
| `nan_output` | one NaN in a fine array | 0 | 0 | -, -, -, - |
| `string_values` | correct values stored as strings | 0 | 0 | -, -, -, - |
| `object_array` | correct values in an object (pickled) array | 0 | 0 | -, -, -, - |
