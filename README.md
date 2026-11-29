# Game-theoretic MARL for Unitree Go2

## Go2 reward-allocation experiments (2026-11-27, current)

[Code snapshot, analysis plans, per-seed results and analysis scripts](paper_artifacts/go2_20261127/README.md)

With 20 training seeds per method and hypotheses fixed in advance, the method reduces falls on low-friction ground (friction coefficient 0.30) from 23.2 to 4.4 per 100 episodes relative to cooperative training of the same two policies. Giving the auxiliary signal to the stance policy alone, or to both policies with the same sign, gives comparable fall rates (3.4 and 5.0), so the reduction is not specific to the zero-sum form. A single policy matched in objective, training budget and parameter count falls 12.6 times per 100 episodes. No reliable difference was found under strong pushes. These experiments supersede the three-seed comparison of 2026-09-15 below. They use more seeds and a low-friction condition that sets the friction of both ground and robot, so use the November results. The code at the repository root is the earlier release. The frozen source of the November experiments is in `paper_artifacts/go2_20261127/source_snapshot/`.

[MASQ-style baseline comparison and hyperparameter sensitivity summary (Chinese)](docs/ADDITIONAL_EXPERIMENTS_zh.md): four-scenario results, final training rewards, three-seed statistics and tradeoffs.

## Go2 analytic-KL comparison and sensitivity (2026-09-15, superseded)

[Selected paper artifacts](paper_artifacts/go2_20260915/README.md) · [Full paper ZIP and final models](https://github.com/C-github123/game-theoretic-marl-robot-control/releases/tag/go2-paper-20260915)

Includes the three-seed MASQ-style four-leg cooperative baseline comparison and the seven-configuration q_scale / kappa / q_clip sensitivity experiment. See the linked protocol and limitations before using the tables.


[中文教程](README.zh-CN.md)

This repository provides the training, playback, evaluation, and metric-inspection code for
role-specific MAPPO control of a Unitree Go2 in NVIDIA Isaac Gym.

## Video demos

The GIF previews play automatically. Click a preview to open the full MP4.

| Normal locomotion | Low-friction locomotion |
|---|---|
| [![Normal locomotion](media/demos/normal_walk.gif)](https://raw.githubusercontent.com/C-github123/game-theoretic-marl-robot-control/main/media/demos/normal_walk.mp4) | [![Low-friction locomotion](media/demos/low_friction.gif)](https://raw.githubusercontent.com/C-github123/game-theoretic-marl-robot-control/main/media/demos/low_friction.mp4) |
| Push disturbance | Command changes |
| [![Push disturbance](media/demos/push_disturbance.gif)](https://raw.githubusercontent.com/C-github123/game-theoretic-marl-robot-control/main/media/demos/push_disturbance.mp4) | [![Command changes](media/demos/command_change.gif)](https://raw.githubusercontent.com/C-github123/game-theoretic-marl-robot-control/main/media/demos/command_change.mp4) |

## 1. Requirements

- Linux
- Python 3.8–3.10
- NVIDIA GPU and a CUDA-compatible PyTorch build
- NVIDIA Isaac Gym Preview 4, installed separately

Isaac Gym is not bundled in this repository. Install it in the same Python environment before
running the simulator.

## 2. Install

```bash
git clone https://github.com/C-github123/game-theoretic-marl-robot-control.git
cd game-theoretic-marl-robot-control

python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

The Go2 URDF and meshes are expected under:

```text
resources/robots/go2/
```

Run commands from the repository root so asset and log paths resolve correctly.

## 3. Run offline checks

These checks exercise reward routing and MAPPO updates without launching Isaac Gym:

```bash
python tests/test_mappo_integration_offline.py
python tests/test_rmarl_rewards_offline.py
```

## 4. Run a short training smoke test

```bash
python legged_gym/scripts/train_mappo.py \
  --task=go2_mappo \
  --headless \
  --max_iterations=5 \
  --experiment_name=demo_go2_mappo \
  --run_name=smoke \
  --seed=1 \
  --adv-q-scale=0.0015 \
  --q-kappa=0.20 \
  --q-clip=0.03 \
  --zero-sum-warmup-iter=80 \
  --zero-sum-ramp-end-iter=140
```

Training outputs are written below `logs/` and are ignored by Git.

## 5. Run the three-seed training launcher

The launcher trains the Cooperative and game-theoretic configurations for each seed:

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/train_paper_3seed.sh
```

Override the Python interpreter, GPU, experiment name, or output directory when needed:

```bash
PYTHON_BIN=/path/to/python \
CUDA_VISIBLE_DEVICES=1 \
EXP_NAME=my_go2_runs \
OUT_DIR="$PWD/experiments/my_go2_runs" \
bash scripts/train_paper_3seed.sh
```

## 6. Play a checkpoint

Place a checkpoint in the expected `logs/<experiment>/<run>/` directory, then start the Isaac
Gym viewer:

```bash
python legged_gym/scripts/play_mappo.py \
  --task=go2_mappo \
  --experiment_name=rough_go2_mappo_main3seed_fixed \
  --load_run=May23_22-05-04_zero_sum_q0015_s3_3000 \
  --checkpoint=3000
```

The player also exports the swing and stance policies as TorchScript modules under the selected
experiment's `exported/policies/` directory.

## 7. Run evaluation

The packaged evaluation launcher expects the checkpoint directory mapping described in
[`docs/CHECKPOINTS.md`](docs/CHECKPOINTS.md). After placing the checkpoints at those paths, run:

```bash
OUT_DIR="$PWD/experiments/evaluation" \
CUDA_VISIBLE_DEVICES=0 \
bash scripts/eval_paper_3seed.sh
```

To run a single scenario directly:

```bash
python legged_gym/scripts/eval_mappo_robustness.py \
  --task=go2_mappo \
  --headless \
  --experiment_name=rough_go2_mappo_main3seed_fixed \
  --load_run=May23_22-05-04_zero_sum_q0015_s3_3000 \
  --checkpoint=3000 \
  --eval-scenario=push \
  --eval-out="$PWD/experiments/evaluation/single_run.csv" \
  --eval-run-label=demo
```

Supported evaluation scenarios are `low_friction`, `push`, and `command_change`.

## 8. Inspect your own metric files

The metric utility accepts user-supplied tuning summaries, evaluation CSV files, and paired
scalar histories. It does not require bundled experiment outputs.

```bash
python scripts/audit_metric_calculations.py --help
python scripts/audit_metric_calculations.py tuning-t90 --help
python scripts/audit_metric_calculations.py group-stats --help
python scripts/audit_metric_calculations.py nominal --help
```

## Repository layout

```text
legged_gym/          Go2 environment and train/play/evaluation entry points
rsl_rl_marl/         role-specific MAPPO implementation
resources/           robot URDF and mesh assets
scripts/             training, evaluation, and metric utilities
tests/               offline checks
media/demos/         lightweight README video demonstrations
```

## License

The repository follows the BSD 3-Clause license carried by the upstream Unitree project. See
[`LICENSE`](LICENSE), [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md), and `licenses/` before
redistributing third-party assets or dependencies.

## Go2 hardware preparation

[Deployment package and checks](deploy_go2/README.md). Includes CPU actors, observation/routing, motor mapping and read-only SDK2 probes. Real motor control is not implemented; the bundled default policy has unresolved full-scale simulation failures.
