# Go2 reward-allocation experiments, November 2026

This folder holds the code, plans, per-seed results and analysis scripts of the experiments run between
2026-11-13 and 2026-11-29. They are the basis of the paper and supersede the three-seed comparison in
`../go2_20260915/`.

## What changed relative to `go2_20260915`

- More training seeds: 20 per method in the confirmatory comparisons and 8 per method in the benchmark, against 3.
- The low-friction condition sets the friction of the ground and of the robot to 0.30. The September protocol set
  the ground only, so the two sets of low-friction numbers are not comparable.
- More comparators: cooperative training of the same two policies, five other allocations of the auxiliary signal,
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
in fall rate after Holm adjustment.

## The reduction is not specific to the zero-sum form (E8, H6-H9)

Four other coefficient pairs were trained with the same auxiliary signal as the proposed method, 20 seeds each
(201-220). The plan was locked on 2026-11-27 before any of these runs started. It fixed the tests, a comparability
margin of 9.38 falls per 100 episodes, and the rule that the reduction is reported as not specific to the zero-sum
form if at least one of the four hypotheses is not supported.

| Allocation (stance, swing) | Low-friction falls per 100 episodes | Proposed minus allocation [95% CI] | Holm p | Outcome |
| --- | ---: | --- | ---: | --- |
| Proposed (1, -1) | 4.4 +/- 7.1 | | | |
| Same sign (1, 1), H6 | 5.0 +/- 6.2 | -0.6 [-4.8, 3.7] | 1 | not supported, comparable |
| Stance only (2, 0), H8 | 3.4 +/- 6.1 | +1.0 [-3.2, 5.2] | 1 | not supported, comparable |
| Cooperative (0, 0), H1 | 23.2 +/- 12.6 | -18.8 [-25.4, -12.2] | 3.0e-6 (unadjusted) | supported |
| Reversed (-1, 1), H7 | 23.1 +/- 15.3 | -18.6 [-26.4, -10.9] | 2.4e-5 | supported |
| Swing only (0, -2), H9 | 31.5 +/- 21.2 | -27.1 [-37.4, -16.7] | 4.0e-6 | supported |

The three allocations with a positive stance coefficient have 3.4 to 5.0 falls per 100 episodes. The three with a
zero or negative stance coefficient have 23.1 to 31.5. The reduction follows the coefficient of the stance policy.
The zero-sum form is one of three tested allocations that give it, and it is not necessary for it. Under 1.5x pushes
the swing-only allocation falls more often than the proposed method (80.8 against 43.4, unadjusted p = 3.6e-4), and
the other three do not differ from it. Report: `experiment_control/paper_v3/PAPER_V3_E8_REPORT.md`.

![Sign structure](figs/fig_sign_structure.png)
![Confirmatory comparison](figs/fig_confirmatory.png)
![Friction sweep](figs/fig_friction_sweep.png)
![Ablation](figs/fig_ablation.png)

## Reward form

Every two-policy method uses `r_i = b_i + c_i * q` with base rewards `b_i = R_D + C_i` (shared task reward plus the
role-specific term) and one auxiliary signal `q = clip(q_scale * (S_prog - kappa * S_pose), -q_clip, q_clip)` built
from standardized progress and posture scores. The methods differ only in the coefficient pair `(c_stance, c_swing)`
and in the parameters of `q`: proposed (1, -1), cooperative (0, 0), same sign (1, 1), reversed (-1, 1), stance only
(2, 0), swing only (0, -2), asymmetric (4/3, -2/3). Only the auxiliary contributions of the proposed pair are
zero-sum. The full rewards are not.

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
- `experiment_control/paper_v3/`: cooperative posture-shaping control (H4, H5), sign structure (H6-H9), friction
  sweep, ablation, additional conditions, fall causes, MuJoCo transfer: launchers, scheduler, evaluators, analysis
  scripts, plans, reports, deviations. The swing-only pair is the method `cooperative` with its coefficient pair
  replaced in memory by `launcher_e8.py`, so its run metadata says `cooperative`.
- `analysis/`: `per_seed_results.csv` (one row per trained policy and test condition), `alt_metrics_per_seed.csv`
  (falls per robot-minute, environments with a fall, time to first fall, computed from the per-episode records by
  `aggregate_alt_metrics.py`), `gen_tables.py`, `gen_metric_sensitivity.py`, `gen_sign_structure.py`,
  `make_figures.py`, `stats_local.py`, and `verify_claims.py` with `verify_metric_sensitivity.py`,
  `verify_sign_structure.py` and `verify_single_policy.py`, which recompute every number quoted in the paper, including the permutation p values.
  `verify_claims.py` needs the manuscript source, which is not in this repository while the paper is under review.
- `figs/`: the four result figures.
- `SHA256SUMS`: digests of the files in this folder.

In the data and the scripts, `V3_wide_angvel_kappa` is the proposed method, `P0_default` and `proposed_zero_sum`
are the same allocation with the default signal parameters, and `C0_cooperative` and `cooperative` are the
cooperative baseline. `E8_same_sign`, `E8_reversed`, `E8_one_sided` and `E8_swing_only` are the same-sign, reversed,
stance-only and swing-only allocations with the selected signal parameters. `one_sided` in the benchmark is the
stance-only allocation with the default parameters. `E9_single_matched` is the matched single policy.

## Analysis plans

Hypotheses, endpoints, seeds, tests and decision rules were written down before the corresponding policies were
trained. The plans were hashed when written. They were kept with the experiment and were not deposited in a public
registry before the runs.

| Plan | File | SHA-256 |
| --- | --- | --- |
| Selection stage | `experiment_control/method_v2/STAGE1_PLAN.md`, `STAGE1_PLAN_v2.md` | `8beba7b0...12eb3`, `45bf243b...6bfa3` |
| H1-H3 | `experiment_control/method_v2/STAGE2_PREREGISTRATION.md` | `6e96e8e8...eb950` |
| H4-H5 and exploratory analyses | `experiment_control/paper_v3/PAPER_V3_PREREGISTRATION.md` | `0393f1c4...cc83f` |
| H6-H9 (E8, sign structure) | `experiment_control/paper_v3/PAPER_V3_E8_PREREGISTRATION.md` | `95374f96...20e4c` |
| H10 (E9, matched single policy) | `experiment_control/paper_v3/PAPER_V3_E9_PREREGISTRATION.md` | `286693cd...99d59` |

## E9: single policy matched in objective, budget and parameter count (H10)

One policy outputs all 12 joint commands and is trained on the mean of the two base rewards,
`R_D + 0.5 (C_stance + C_swing)`, with the same budget and an actor of 389,682 parameters against 387,864 for the two
role actors together (hidden layers 744, 372, 186). Seeds 201-220. The plan was locked on 2026-11-28 before any E9
run started.

| Low friction, falls per 100 episodes | Mean +/- SD | Proposed minus row [95% CI] | p |
| --- | ---: | --- | ---: |
| Proposed (two policies, auxiliary signal) | 4.4 +/- 7.1 | | |
| Matched single policy, H10 | 12.6 +/- 14.0 | -8.2 [-15.4, -1.0] | 0.025 |
| Cooperative two-policy baseline | 23.2 +/- 12.6 | -18.8 [-25.4, -12.2] | 3.0e-6 |

H10 is supported, with a smaller effect than H1. The matched single policy also fell less often than the cooperative
two-policy baseline (p = 0.017, secondary), so the role decomposition alone costs robustness on low friction and the
auxiliary signal on the stance reward more than recovers it. Under 1.5x pushes there is no difference (p = 0.56).
The single policy did not receive the auxiliary signal. Report: `experiment_control/paper_v3/PAPER_V3_E9_REPORT.md`.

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
without reaching significance against the cooperative baseline. The sign-structure comparison covers five coefficient
pairs at one magnitude. Operations logs (`DEVIATIONS.md`) are published as written, except that one other user's
account name on the shared server was replaced by `<another account>`.

## 中文说明

本目录是 2026 年 11 月实验的代码、分析计划、逐种子结果和分析脚本，是论文的依据，取代 `../go2_20260915/` 中三个种子的对比。
主要结论：低摩擦（μ = 0.30）跌倒率从每百回合 23.2 降到 4.4（各 20 个训练种子，事先固定假设）。
把同样的姿态项同号加给两个角色不能复现这一效果。强推力下没有可靠差异。
十一月的低摩擦条件同时设置地面和机器人的摩擦系数，与九月的数字不可比，请以本目录为准。
符号结构实验（E8）的结果：把辅助信号只给支撑腿策略 (2, 0) 或同号给两个策略 (1, 1)，跌倒率与本文方法相当（3.4、5.0 对 4.4）。
只给摆动腿策略 (0, -2) 或反号 (-1, 1) 则没有改善（31.5、23.1）。
因此这一改善并不是零和形式特有的，起作用的是支撑腿策略的系数为正。
单策略匹配基线（E9）：目标、训练预算和参数量都对齐的单个策略，低摩擦跌倒率 12.6，本文方法 4.4（p = 0.025），优势比对合作基线小；它比合作的双策略基线（23.2）跌得少。
