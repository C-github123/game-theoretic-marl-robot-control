# Go2 reward-allocation experiments, November 2026

This folder holds the code, plans, per-seed results and analysis scripts of the experiments run between
2026-11-13 and 2026-11-27. They are the basis of the paper and supersede the three-seed comparison in
`../go2_20260915/`.

## What changed relative to `go2_20260915`

- More training seeds: 20 per method in the confirmatory comparisons and 8 per method in the benchmark, against 3.
- The low-friction condition sets the friction of the ground and of the robot to 0.30. The September protocol set
  the ground only, so the two sets of low-friction numbers are not comparable.
- More comparators: cooperative training of the same two policies, four other allocations of the auxiliary signal,
  a leg-based baseline and single-agent PPO.
- Hypotheses, endpoints, seeds and tests of the confirmatory comparisons were fixed before the policies were trained.
- The auxiliary signal uses the configuration selected among five candidates on four separate seeds (posture weight
  0.5, orientation width 0.4, angular-velocity weight 0.25).

Use the November results. The September tables are kept for the record and are not used in the paper.

## Main results (training seed is the unit of analysis)

| Comparison on low-friction ground (mu = 0.30) | Proposed | Comparator | Difference [95% CI] | p |
| --- | ---: | ---: | --- | ---: |
| H1: cooperative training, 20 + 20 seeds | 4.4 | 23.2 | -18.8 [-25.4, -12.2] | 3.0e-6 |
| H3: default signal parameters, 20 + 12 seeds | 4.4 | 30.9 | -26.5 [-44.8, -8.2] | 9.8e-5 (Holm) |
| H4: cooperative + posture term for both roles, 20 + 20 seeds | 4.4 | 26.0 | -21.5 [-29.8, -13.2] | 6.0e-6 |

Values are falls per 100 episodes. The three comparisons also hold for falls per robot-minute, for the share of
environments with at least one fall, and for the time to the first fall (all permutation p < 1e-4, exploratory).
Not supported: fewer falls under 1.5x pushes (H2, 43.4 against 50.0, p = 0.57;
H5, p = 0.37). No policy of these methods fell on nominal ground. The reduction holds for friction coefficients from
0.15 to 0.40. With eight seeds per method the benchmark against other allocations and baselines shows no difference
in fall rate after Holm adjustment, and there the one-sided allocation, trained with the default signal parameters,
has the lowest low-friction fall rate. Whether opposite signs are needed is the subject of E8 below.

![Confirmatory comparison](figs/fig_confirmatory.png)
![Friction sweep](figs/fig_friction_sweep.png)
![Ablation](figs/fig_ablation.png)

## Reward form

Every two-policy method uses `r_i = b_i + c_i * q` with base rewards `b_i = R_D + C_i` (shared task reward plus the
role-specific term) and one auxiliary signal `q = clip(q_scale * (S_prog - kappa * S_pose), -q_clip, q_clip)` built
from standardized progress and posture scores. The methods differ only in the coefficient pair `(c_stance, c_swing)`
and in the parameters of `q`: proposed (1, -1), cooperative (0, 0), same sign (1, 1), reversed (-1, 1), one-sided
(2, 0), asymmetric (4/3, -2/3). Only the auxiliary contributions are zero-sum. The full rewards are not.

## Contents

- `source_snapshot/`: the frozen training source used by every run (code hash `2faa248c...cfcf2`, see
  `SOURCE_MANIFEST.json`). Meshes are not duplicated here. They are in `resources/robots/go2/` at the repository root.
  The code at the repository root is the earlier release and does not contain the coefficient-pair allocation, the
  leg-based and single-agent baselines, or the evaluation protocol used here. Use this snapshot to reproduce the
  November experiments.
- `experiment_control/frozen_evaluator_and_statistics/`: the evaluator and the statistics functions shared by all
  reported experiments.
- `experiment_control/benchmark_analysis/`: analysis of the benchmark (seeds 1-8) and the push levels.
- `experiment_control/method_v2/`: selection stage (seeds 101-104) and confirmatory stage H1-H3 (seeds 201-220):
  launcher, evaluator, plans with SHA-256 files, reports, deviations.
- `experiment_control/paper_v3/`: cooperative posture-shaping control (H4, H5), friction sweep, ablation, additional
  conditions, fall causes, MuJoCo transfer: launcher, scheduler, evaluators, analysis scripts, plan, reports,
  deviations.
- `analysis/`: `per_seed_results.csv` (one row per trained policy and test condition), `alt_metrics_per_seed.csv`
  (falls per robot-minute, environments with a fall, time to first fall, computed from the per-episode records by
  `aggregate_alt_metrics.py`), `gen_tables.py`, `gen_metric_sensitivity.py`, `make_figures.py`, `stats_local.py`, and
  `verify_claims.py` with `verify_metric_sensitivity.py`, which recompute every number quoted in the paper,
  including the permutation p values. `verify_claims.py` needs the manuscript source, which is not in this
  repository while the paper is under review.
- `figs/`: the three result figures.
- `SHA256SUMS`: digests of the files in this folder.

In the data and the scripts, `V3_wide_angvel_kappa` is the proposed method, `P0_default` and `proposed_zero_sum`
are the same allocation with the default signal parameters, and `C0_cooperative` and `cooperative` are the
cooperative baseline.

## Analysis plans

Hypotheses, endpoints, seeds, tests and decision rules were written down before the corresponding policies were
trained. The plans were hashed when written. They were kept with the experiment and were not deposited in a public
registry before the runs.

| Plan | File | SHA-256 |
| --- | --- | --- |
| Selection stage | `experiment_control/method_v2/STAGE1_PLAN.md`, `STAGE1_PLAN_v2.md` | `8beba7b0...12eb3`, `45bf243b...6bfa3` |
| H1-H3 | `experiment_control/method_v2/STAGE2_PREREGISTRATION.md` | `6e96e8e8...eb950` |
| H4-H5 and exploratory analyses | `experiment_control/paper_v3/PAPER_V3_PREREGISTRATION.md` | `0393f1c4...cc83f` |
| H6-H9 (E8, running) | `experiment_control/paper_v3/PAPER_V3_E8_PREREGISTRATION.md` | `95374f96...20e4c` |

## E8: sign structure at the selected configuration (in progress)

E8 trains four other coefficient pairs with the selected signal parameters, 20 seeds each: same sign (1, 1), reversed
(-1, 1), stance only (2, 0) and swing only (0, -2). Its plan was locked on 2026-11-27 before any E8 run started and is
published here before the results exist. The plan fixes the interpretation: if any of the four comparisons is not
supported, the paper must say that the low-friction reduction is not specific to the antisymmetric form. No E8
outcome is in this folder.

## Regenerating tables and figures

Python with numpy, scipy and matplotlib:

```bash
cd paper_artifacts/go2_20261127/analysis
python gen_tables.py      # writes tables/*.tex
python make_figures.py    # writes ../figs/*.pdf
```

## Limits

All results come from simulation of one robot on flat ground with forward velocity commands and a fixed trot. No
closed-loop stability guarantee is claimed. The MuJoCo transfer points in the same direction as the Isaac Gym result
without reaching significance against the cooperative baseline. Operations logs (`DEVIATIONS.md`) are published as
written, except that one other user's account name on the shared server was replaced by `<another account>`.

## 中文说明

本目录是 2026 年 11 月实验的代码、分析计划、逐种子结果和分析脚本，是论文的依据，取代 `../go2_20260915/` 中三个种子的对比。
主要结论：低摩擦（μ = 0.30）跌倒率从每百回合 23.2 降到 4.4（各 20 个训练种子，事先固定假设）。
把同样的姿态项同号加给两个角色不能复现这一效果。强推力下没有可靠差异。
十一月的低摩擦条件同时设置地面和机器人的摩擦系数，与九月的数字不可比，请以本目录为准。
符号结构是否必要由 E8 检验，计划已锁定并随本目录公开，结果尚未产生。
