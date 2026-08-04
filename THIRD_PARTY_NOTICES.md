# Third-party notices

This release candidate was extracted from a Unitree RL Gym-derived workspace and includes
components derived from Unitree RL Gym, legged_gym, rsl_rl-style training code, and NVIDIA Isaac
Gym interfaces.

- The repository root `LICENSE` preserves the Unitree BSD 3-Clause notice found at the source
  workspace root.
- `licenses/legged-gym-BSD-3-Clause.txt` preserves the ETH Zurich/NVIDIA BSD 3-Clause notice found
  under the source `legged_gym` package.
- NVIDIA Isaac Gym is not included. Users must obtain it separately and comply with NVIDIA's
  license.
- PyTorch, NumPy, SciPy, Matplotlib, Pillow, TensorBoard and PyYAML are external dependencies and
  are not vendored here.

The historical legged_gym license refers to additional `licenses/assets` and
`licenses/dependencies` files, but those files were absent from the available `new/mappo_zero`
snapshot. In particular, no asset-specific license accompanied the Go2 URDF/DAE files. Their
redistribution status must be confirmed before changing this repository from private to public.

