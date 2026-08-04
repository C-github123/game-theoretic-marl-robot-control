# Game-theoretic Reward Allocation for Multi-agent Reinforcement Learning in Robotic Control

This repository contains the paper-oriented Unitree Go2 implementation extracted from the
`new/mappo_zero` experiment tree. It implements role-specific MAPPO with separate swing and
stance actors, two role-specific centralized critics, gait-phase role masks, and an
EMA-normalized zero-sum reward allocation term.

The repository is intentionally compact: exploratory runs, videos, intermediate checkpoints,
TensorBoard caches, and local tool state are excluded. Canonical paper checkpoints and scalar
histories are distributed as GitHub Release artifacts instead of Git objects.

## Method

The final paper launcher uses:

```text
q_raw = S1_bar - 0.20 * S2_bar
q_t   = clip(0.0015 * alpha_k * q_raw, -0.03, 0.03)

stance_reward = shared_reward + cooperative_reward + q_t
swing_reward  = shared_reward + cooperative_reward - q_t
```

`alpha_k` is zero through iteration 80, ramps linearly to one by iteration 140, and remains one
thereafter. Cooperative MAPPO uses the same role-specific architecture and cooperative rewards
with `q_t` disabled.

The complete paper configuration is recorded in [`configs/paper_final.yaml`](configs/paper_final.yaml).
The YAML file is a provenance manifest; the supplied launchers pass the corresponding values to
the existing CLI.

## Repository layout

```text
legged_gym/                 Go2 environment, reward allocation, train/play/eval entry points
rsl_rl_marl/                two-actor/two-critic MAPPO, GAE, PPO update and rollout storage
resources/robots/go2/       Go2 URDF and meshes (license review required before public release)
configs/paper_final.yaml    final method and evaluation parameters
scripts/                    portable train/eval/statistics/plot launchers
paper_results/              canonical 18-row robustness data, summaries and final figures
tests/                      lightweight CPU-only algorithm/reward checks
```

## Environment

The recorded training environment used Python 3.8.20 and PyTorch 2.3.1. NVIDIA Isaac Gym
Preview 4 must be obtained and installed separately under NVIDIA's terms; it is not bundled.
Install a CUDA-compatible PyTorch build first, install Isaac Gym, then run:

```bash
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

Run the entry points from the repository checkout: robot assets are resolved relative to the
checkout root. A relocatable wheel layout has not been validated.

The historical environment pinned NumPy 1.20, which is incompatible with the installed modern
Pillow/Matplotlib stack. This release raises the analysis dependency floor to NumPy 1.21; a fully
locked simulator environment was not preserved and should be validated on the target GPU system.

## Offline checks

These do not launch Isaac Gym training:

```bash
python tests/test_mappo_integration_offline.py
python tests/test_rmarl_rewards_offline.py
python scripts/summarize_robustness.py
```

To redraw the robustness figures after installing a compatible plotting stack:

```bash
python scripts/plot_robustness_final_main.py
```

## Training and evaluation

Run the final three training seeds sequentially:

```bash
bash scripts/train_paper_3seed.sh
```

For evaluation, extract the checkpoint Release artifact at the repository root so the original
`logs/rough_go2_mappo_main3seed*` directory mapping is restored, then run:

```bash
bash scripts/eval_paper_3seed.sh
```

The evaluator uses 512 environments for 1500 policy steps (about 30 seconds), a fixed paired
environment seed of 1, low friction 0.35/0.30, alternating pushes every two seconds, and command
resampling every second. The release launcher explicitly disables `q_t` for Cooperative and pins
the paper-final `0.0015/0.20/0.03/80/140` allocation parameters for Ours.

## Results and reproducibility status

The canonical robustness source is
[`paper_results/robustness/robustness_eval.csv`](paper_results/robustness/robustness_eval.csv):
18 rows covering three scenarios, two methods and three training seeds. The retained historical
evaluator logs were checked against this CSV field by field before packaging. Those historical
launchers omitted the allocation CLI flags, however, so a paper-final rerun should not be expected
to reproduce the retained reward-derived `role_gap_std` exactly.

Known provenance limitations are documented in
[`docs/REPRODUCIBILITY_NOTES.md`](docs/REPRODUCIBILITY_NOTES.md). Important points:

- the exact training-time Git commit/source snapshot was not preserved;
- the paper T90 values cannot currently be regenerated from the retained scalar histories;
- the stored nominal `97.9% ± 0.3%` reward ratio used a mismatched seed-2 denominator;
- command-change episode length has raw sample standard deviation 96.4, not the reported 45.1;
- all robustness evaluations used three training seeds but a fixed evaluation seed of 1.
- the paper-final parameter provenance of the retained `role_gap_std` values is uncertain.

Accordingly, the method implementation and robustness raw data are preserved, while unresolved
nominal aggregates are clearly marked as provenance rather than canonical truth.

## License and third-party material

The repository root license is the BSD 3-Clause license carried by the upstream Unitree project.
Additional upstream notices are retained in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)
and `licenses/`. The Go2 asset-specific license files referenced by the historical upstream tree
were not present in the available snapshot. Keep this repository private until those asset and
dependency redistribution terms have been confirmed.
