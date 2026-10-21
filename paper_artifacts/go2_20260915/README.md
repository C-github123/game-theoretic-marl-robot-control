# Go2 论文实验材料 / Go2 paper artifacts

## 选定实验

1. **主对比**：`masq_ours_kl_controlled_20260907_212446` 的 analytic-KL 分支，MASQ-K 与 Ours-K，训练种子 1/2/3，固定最终 `model_3000.pt`，每个方法四场景共 12 次评估。论文主表使用这一版本；历史 legacy 控制器结果仅为附录背景。
2. **超参数 sensitivity**：`zero_sum_hparam_sensitivity_analytic_kl_20260909_112534`，中心 `(q_scale, kappa, q_clip)=(0.0015,0.20,0.03)`。单因素扫描 7 个独立配置 × 3 种子；中心复用主对比 Ours-K，18 个新增模型的 72 次四场景评估在本次整理时补齐。所有模型均为迭代 3000，未按评估表现挑选种子或 checkpoint。

| 参数 | 低值 | 中心 | 高值 |
|---|---:|---:|---:|
| q_scale | 0.00075 | 0.00150 | 0.00300 |
| kappa | 0.10 | 0.20 | 0.40 |
| q_clip | 0.015 | 0.030 | 0.060 |

## 写论文从这里开始

- `PAPER_NOTES_zh.md`：方法、结果、指标口径和可使用的中文表述。
- `SENSITIVITY_RESULTS_zh.md`：根据完整扫描表生成的范围与跌倒统计。
- `tables/main_comparison.{md,tex}`：主对比表；数值 CSV 文件名为 `main_comparison_summary.csv`，逐种子为 `main_comparison_per_seed.csv`。
- `tables/hyperparameter_sensitivity.{md,tex}` 及 `_summary.csv` / `_per_seed.csv`：完整 sensitivity 表。
- `figures/`：新 sensitivity 图，PDF 可用于排版，PNG 可预览。
- `comparison/paper_finalization/`：已有中英文论文段落、事件表、主对比图和限制说明。
- `comparison/eval/`、`sensitivity/eval/`：场景汇总、逐步数据、逐 episode / event 数据和协议。
- `comparison/checkpoints/`、`sensitivity/checkpoints/`：最终模型、训练曲线、实际配置及完成凭证。
- `*/source_snapshot/`：实验源码快照；`sensitivity/audit/evaluation_adapter.diff` 记录本次评估入口适配，指标/事件实现保持冻结版本。
- `SOURCE_PROVENANCE.json`、`SHA256SUMS`、`VALIDATION.json`：来源、完整性和验证结果。

## Baseline contract

MASQ-style four-leg cooperative MARL baseline uses FL, FR, RL, RR as four agents. A single shared actor receives the same 54D full robot/gait observation plus a 4D one-hot leg identity (58D total). Each evaluation outputs only that leg's three joint actions, assembled into the robot's 12D action using named joints. A centralized 54D-input global critic predicts a scalar team value. All legs receive the identical team reward, and no proposed zero-sum q_t is computed. This is an adapted MASQ-style baseline, not a full reproduction of the original MASQ paper.

## Protocol and limitations

Training: 4096 environments, 24 rollout steps, 3000 iterations, training seeds 1–3, analytic Gaussian KL learning-rate controller. Evaluation: 512 environments, evaluation seed 1, 1500 measured steps (~30 s), deterministic actions, nominal / low_friction / push_disturbance / command_change. Report mean ± sample SD across training seeds (ddof=1).

Projected-gravity-x RMS is a dimensionless component-based posture proxy, not a pitch or roll angle. Zero observed falls applies only to these finite evaluation windows. Equal analytic-KL formulas do not imply identical whole-robot KL constraints across different policy action dimensions. The baseline comparison changes agent structure and reward assignment together and does not isolate the causal contribution of zero-sum allocation. No statistical significance claim is made from three seeds.

## Offline regeneration

Use Python with numpy, pandas and matplotlib:

```bash
python analyze_results.py
sha256sum -c SHA256SUMS
```

The archive includes raw data required by `analyze_results.py`; the compact GitHub directory contains the ready-to-use tables, figures, descriptions and code. Download the Release ZIP for full offline regeneration and models. Source records retain original absolute paths for provenance; those original machine paths are not prerequisites for offline table regeneration. Historical scripts may use original-machine paths. See `REPRODUCIBILITY.md` for simulation replay requirements.

The historical `sensitivity/audit/historical_sensitivity_audit.md` describes a then-incomplete recovery run. The current `verified_training_inventory.json` supersedes that status: all 18 new final checkpoints were independently verified, including recovered q_clip=0.015 seed 1. Historical q_abs and q_clip_frac logs are duration-normalized accumulated quantities; q_clip_frac must not be described as a fraction in [0,1].

## q_clip 结果边界

三个 q_clip 设置在同一种子下的最终 checkpoint 完全相同，已导出的 clipping 指标均为零。必须连同 `QCLIP_INTERPRETATION.md` 和 `sensitivity/audit/qclip_identity_audit.json` 一起解释，不能据此声称裁剪机制有效。

## 最终训练 reward 补充（2026-10-21）

[中文对比与 sensitivity 汇总](../../docs/ADDITIONAL_EXPERIMENTS_zh.md) 补充最后迭代训练 reward 表，包含已补齐的 q_clip=0.015 三种子统计。数据见 `tables/final_training_reward_per_seed.csv` 与 `tables/final_training_reward_summary.csv`，使用 `python summarize_training_reward.py` 重建。本补充不改变历史归档与已有评估结果。
