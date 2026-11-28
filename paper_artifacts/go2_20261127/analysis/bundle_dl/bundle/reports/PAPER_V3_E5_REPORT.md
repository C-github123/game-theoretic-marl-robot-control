# PAPER_V3 E5: MuJoCo sim-to-sim transfer (exploratory, descriptive)

Status: complete. All 76 checkpoint x friction jobs ran (760 episodes). Only CPU was used (CUDA_VISIBLE_DEVICES=""). No policy was tuned, and no checkpoint, existing file or other process was touched. The protocol was appended to `_paper_v3/DEVIATIONS.md` before any comparison run. Before that, only the fidelity check had been run.

## Files
- Runner: `_paper_v3/E5_mujoco/run_mujoco.py`. Batch script: `run_all.sh`. Analysis: `analyze_e5.py`. Port diagnostics: `diag.py`. Setup check: `inspect_setup.py`.
- Outputs are in `/data/xiuze_xia/jingwen/paper_v3_runs/E5_mujoco/`:
  - `{nominal,low}/<group>_seed<k>.csv`: per-episode results.
  - `e5_all_episodes.csv`
  - `e5_analysis.json`: seed-level values, summaries and tests.
  - `fidelity/`: fidelity-check CSVs and traces.
  - `logs/`

## Protocol (as registered in DEVIATIONS.md)
- **Model.** Stock Unitree MJCF `/data/xiuze_xia/jingwen/unitree_mujoco/unitree_robots/go2/scene.xml`. The file is unchanged on disk. In memory, the scene's stair/obstacle boxes on +x are given contype/conaffinity 0, which leaves a flat plane. The stock joint damping 0.1, armature 0.01 and frictionloss 0.2 are kept.
- **Simulation and control (mirrors the training config, `unified_config.json`):**
  - sim dt 0.005 s, decimation 4, so the policy runs at 50 Hz.
  - P control with kp 20 and kd 0.5, recomputed at every sim step. action_scale is 0.25.
  - Torques are clipped to the URDF effort limits: hip 23.7, thigh 23.7, calf 35.55 Nm. The MJCF knee ctrlrange of 45.43 Nm never binds.
  - clip_actions and clip_obs are both 100.
- **Joint order.** The Isaac DOF order is FL, FR, RL, RR (hip/thigh/calf). This is identical to the MJCF qpos order. The MJCF actuator order is FR, FL, RR, RL, so actuators are mapped by joint name.
- **Observations (54-d).** Mirror `GO2RobotMAPPO._compose_local_obs`:
  - base linear velocity (world to body via the MuJoCo quaternion wxyz) x2
  - base angular velocity (MuJoCo free-joint angular velocity is already in the body frame) x0.25
  - projected gravity
  - commands x [2, 2, 0.25]
  - (q - default) x1, and qd x0.05
  - the applied (routed) actions
  - a role mask in canonical leg order: the swing mask for the swing actor, the stance mask for the stance actor
  - sin/cos of the phase
- **Gait clock.** phase = (episode_length*0.02 % 0.5)/0.5, computed in float32. Per-leg offsets are FL/RR 0 and FR/RL 0.5. The stance threshold is 0.55.
- **Action routing.** Uses `_stance_weight_by_canonical_leg` with a smoothing window of 0.04, then `route_actions_by_leg` (w*stance + (1-w)*swing).
- **PPO.** Uses obs = stance-mask obs (`GO2RobotPPO.get_observations`) and direct actions.
- **Policy restore** follows `unified_eval.py`:
  - The checkpoint sha256 is checked against `RUN_COMPLETE.json`, and `iter`/`controller_mode` are checked.
  - The weights are loaded strictly into the frozen `MultiAgentActorCritic` / `ActorCritic` classes, imported from the snapshot files.
  - Actions come from `act_inference`, i.e. the deterministic mean.
  - These policies have **no observation normalizer**. The checkpoint's `prog_rms`/`pose_rms` are reward normalizers used only in q_t, so they have no effect on actions.
- **Reset.** Mirrors Isaac: base at (0, 0, 0.42) with identity orientation; joints = default x U(0.5, 1.5); base lin/ang velocity U(-0.5, 0.5); then one zero-action step (`BaseTask.reset`). The noise RNG is numpy `default_rng(5000+e)`, e = 0..9, and is identical for every checkpoint and friction.
- **Seeds and episodes.** V3 201-210, C0 201-210, P0 201-210, PPO 1-8. 10 episodes of 20 s (1000 policy steps) per checkpoint per friction.
- **Command schedule (vx, vy, yaw):**
  - 0-5 s: (0.5, 0, 0)
  - 5-10 s: (0.3, 0, 0)
  - 10-15 s: (0.6, 0, 0)
  - 15-20 s: (0.45, 0, 0)

  All values are inside the training range. The evaluator's one-step lag in the command shown to the policy after a switch is mirrored.
- **Fall (ends the episode).** Mirrors `check_termination`: |pitch| > 1.0, or |roll| > 0.8, or contact force > 1 N on the base trunk collision box. Head geoms are excluded because Head_upper/Head_lower are separate, non-terminating links in Isaac. A non-finite state also counts as a fall.
- **Tracking error.** Mean of ||cmd_xy - v_xy(body)|| over the steps after the first 1 s, until the fall or the end of the episode.
- **Friction.** In both settings, only the sliding coefficient `geom_friction[:,0]` matters. MuJoCo takes the friction of the higher-priority geom; at equal priority it takes the element-wise max.
  - **Nominal** = MJCF default. The floor is 1.0, robot geoms 0.4, and the foot spheres 0.4 with priority=1. So the effective foot-floor μ is **0.4**, not the 1.0 used in Isaac nominal.
  - **Low** = `geom_friction[:,0]` set to 0.30 on the floor and on every robot collision geom, so every robot-floor contact has μ = 0.30.

## Fidelity check (run before the comparison)
V3 seed 201 and C0 seed 201, nominal friction, constant vx = 0.5, 3 x 20 s each:
- **No falls** in 6/6 episodes. Gait is a stable trot.
- **V3:** mean vx 0.410, tracking error 0.092, yaw-rate error 0.033 rad/s.
- **C0:** mean vx 0.402, tracking error 0.100.
- **Lateral drift:** final y was 0.2-1.0 m after about 8 m of travel.

Verdict: **PASS**. The port walks stably and tracks with about an 18-20% speed deficit.

Isaac reference (stage-2 `eval_method_v2/nominal`, same seeds): tracking error 0.033 (V3) and 0.034 (C0), 0 falls. MuJoCo tracking is therefore about 2.5-3x worse. That gap is a sim-to-sim gap, not a broken port.

Port diagnostics (`diag.py`, V3 201; simulator-side variants only, never used for the comparison):
- **Base height.** Mean base height in MuJoCo is about 0.242 m. The policy walks crouched. Isaac training shows the same: the final `rew_base_height` of -0.0543 implies |z - 0.32| ≈ 0.074, i.e. z ≈ 0.246. With zero action at kp = 20, the robot also sags to z ≈ 0.258, with the calves about 0.3 rad below default.
- **Joint friction.** Removing the MJCF frictionloss, damping and armature raises vx from 0.41 to 0.47. So the speed deficit is mostly caused by the stock MJCF joint friction and damping that the URDF/Isaac model lacks.
- **Other variants.** Foot μ = 1.0 changes vx to 0.40, and sim dt 0.001 x 20 gives 0.41. Neither changes the result materially.
- No torque saturation was observed.

## Results (seed-level mean ± SD over seeds; falls per 100 episodes)

| Friction | Group | Seeds | Falls/100 | Total falls | Seeds with ≥1 fall | Tracking err (m/s) | Mean vx | Yaw-rate err |
|---|---|---|---|---|---|---|---|---|
| nominal (MJCF, foot μ = 0.4) | V3 | 10 | 0.0 ± 0.0 | 0/100 | 0 | 0.081 ± 0.006 | 0.382 | 0.033 |
| | C0 | 10 | 1.0 ± 3.2 | 1/100 | 1 | 0.090 ± 0.005 | 0.376 | 0.022 |
| | P0 | 10 | 0.0 ± 0.0 | 0/100 | 0 | 0.085 ± 0.015 | 0.382 | 0.022 |
| | PPO | 8 | 2.5 ± 4.6 | 2/80 | 2 | 0.104 ± 0.063 | 0.369 | 0.045 |
| μ = 0.30 | V3 | 10 | 3.0 ± 9.5 | 3/100 | 1 | 0.112 ± 0.042 | 0.356 | 0.059 |
| | C0 | 10 | 11.0 ± 15.2 | 11/100 | 6 | 0.117 ± 0.022 | 0.360 | 0.142 |
| | P0 | 10 | 15.0 ± 31.0 | 15/100 | 4 | 0.201 ± 0.204 | 0.307 | 0.155 |
| | PPO | 8 | 25.0 ± 27.8 | 20/80 | 5 | 0.333 ± 0.152 | 0.195 | 0.220 |

Seed-level detail (falls/10 episodes):
- **μ = 0.30:**
  - V3: all 3 falls come from seed 207. Seeds 207 and 210 also have the highest tracking error (about 0.18).
  - C0: 2, 5, 1, 1, 0, 0, 1, 0, 0, 1.
  - P0: seed 202 fell in 10/10 episodes and seed 208 nearly stalled (vx 0.05).
  - PPO: 2, 5, 0, 0, 0, 7, 1, 5.
- **Nominal:** the falls are C0 seed 202 (1), PPO seed 4 (1, with vx 0.24) and PPO seed 6 (1).
- **Fall causes:** mostly orientation (roll/pitch). There were some trunk contacts: C0 at μ 0.30, and one PPO episode.

### Permutation tests on seed-level fall rates
Two-sided; `analyze_confirm.permutation_test`, 1,000,000 permutations, seed 20261122. Difference = V3 - comparator in falls/100. Welch 95% CI and Hedges g come from `effect_estimates`. Raw p only, with no multiplicity adjustment.

| Friction | Comparison | Diff | Raw p | Welch 95% CI | Hedges g |
|---|---|---|---|---|---|
| nominal | V3 vs C0 | -1.0 | 1.0 | [-3.26, 1.26] | -0.43 |
| nominal | V3 vs P0 | 0.0 | 1.0 (all zeros) | n/a | n/a |
| nominal | V3 vs PPO | -2.5 | 0.183 | [-6.37, 1.37] | -0.78 |
| μ = 0.30 | V3 vs C0 | -8.0 | 0.262 | [-20.09, 4.09] | -0.60 |
| μ = 0.30 | V3 vs P0 | -12.0 | 0.389 | [-34.65, 10.65] | -0.50 |
| μ = 0.30 | V3 vs PPO | -22.0 | 0.039 | [-45.52, 1.52] | -1.06 |

### Tracking error tests (extra, descriptive)
These were not part of the requested fall-rate tests. They use the same test settings.
- **Nominal:**
  - V3 vs C0: -0.0084, p = 0.0016, g = -1.61.
  - V3 vs P0: -0.0039, p = 0.44.
  - V3 vs PPO: -0.022, p = 0.29.
- **μ = 0.30:**
  - V3 vs C0: -0.0043, p = 0.77.
  - V3 vs P0: -0.088, p = 0.30.
  - V3 vs PPO: -0.220, p = 0.0002.

## Descriptive reading
- At nominal MJCF friction, every group transfers. Falls are rare (0-2.5/100).
- At μ = 0.30, V3 has the fewest falls (3/100, all from one seed). The comparators are higher: C0 11/100, P0 15/100, PPO 25/100.
- Only V3 vs PPO reaches raw p < 0.05 on fall rate (p = 0.039). Its Welch CI still spans 0.
- The V3 vs C0 and V3 vs P0 differences are not distinguishable from seed-to-seed variability at n = 10 seeds with 10 episodes each. The P0 result is dominated by one seed.
- This is exploratory with raw p values only, and should not be read as confirmatory.

## Known port differences and limitations
1. **Joint dynamics.** The stock MJCF has joint frictionloss 0.2 Nm, damping 0.1 and armature 0.01 on every leg joint. The training URDF in Isaac has none (asset armature 0, no `<dynamics>`). This lowers forward speed by about 0.06 m/s in the diagnostic.
2. **Nominal friction is not Isaac nominal.** In the MJCF default, the foot-floor μ is 0.4 because the feet have priority 1. Isaac nominal is 1.0 for both ground and shapes. "Nominal" here is therefore already a fairly low-friction condition, and the gap between nominal and μ = 0.30 is smaller than in Isaac.
3. **Contact model.** MuJoCo soft contacts (elliptic cone, impratio 100, condim 6 on the feet; other robot geoms condim 1, combined to 3 with the floor) differ from PhysX (4 position iterations, contact offset 0.01). Geometry also differs: the MJCF has a trunk box plus head cylinder/sphere, while the URDF has separate head links. Masses and inertias come from the Unitree MJCF.
4. **Base linear velocity.** It is the velocity of the MuJoCo base frame origin. Isaac's root velocity may be the COM velocity of the root link; the offset is about 2 cm, so the effect is negligible.
5. **Isaac knee torque limit** (35.55 Nm, URDF) is applied in software. The MJCF ctrlrange is 45.43 Nm.
6. **Tracking gap vs Isaac.** MuJoCo tracking error is about 0.08-0.09 at nominal, versus about 0.033 in the Isaac nominal eval. Policies walk about 20% slower than commanded, and some drift laterally.
7. **Termination contact.** Checked once per policy step, after the last substep (as in Isaac). Head contacts are recorded separately and are not falls.
8. **Scope.** Flat ground; forward-only commands inside the training range; deterministic actions; no observation noise and no pushes (as in the Isaac formal eval). There are only 10 episodes per checkpoint, so per-seed fall rates are coarse (steps of 10/100).
