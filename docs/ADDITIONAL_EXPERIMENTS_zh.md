# MASQ-style 对比与超参数 sensitivity

本页汇总已完成的两组实验，不是待运行计划。结果来自统一 analytic-KL 协议的训练种子 1/2/3，固定最终 iteration 3000，不按评估表现选择 checkpoint。

## 1. MASQ-style 四腿 cooperative baseline

- FL、FR、RL、RR 分别作为四个 agent，每个只输出自己腿的 3 个关节动作，按关节名称拼成整机 12D action。
- 四腿共享同一个 actor 参数；每腿输入相同的 54D 完整机器人/步态状态，加自己的 4D one-hot leg identity，共 58D。
- 训练使用一个 centralized global critic，输入 54D 全局状态，输出标量 team value。
- 四个 agent 使用完全相同的 team reward，不计算本文提出的 zero-sum q_t。
- 这是 MASQ-style 结构适配 baseline，不声称完整复现原 MASQ 论文。

训练使用 4096 环境、24 rollout steps、3000 iterations。评估使用 512 环境、1500 measured steps（约 30 秒）、确定性动作和 evaluation seed 1。下表为三个训练种子的均值 ± 样本标准差（ddof=1）。MASQ-style / Ours 分别对应原始数据中的 MASQ-K / Ours-K。

| 场景 | 方法 | Tracking error ↓ (m/s) | Foot slip ↓ (m/s) | Projected-gravity-x RMS ↓ | Fall freq. ↓ (%/env-step) | Fall env. ↓ (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Nominal | MASQ-style | 0.0455 ± 0.0094 | 0.0326 ± 0.0032 | 0.0118 ± 0.0044 | 0.00095 ± 0.00165 | 0.130 ± 0.226 |
| Nominal | Ours | 0.0338 ± 0.0012 | 0.0296 ± 0.0027 | 0.0196 ± 0.0023 | 0.00000 ± 0.00000 | 0.000 ± 0.000 |
| Low friction | MASQ-style | 0.0471 ± 0.0103 | 0.0380 ± 0.0044 | 0.0124 ± 0.0053 | 0.00421 ± 0.00729 | 0.130 ± 0.226 |
| Low friction | Ours | 0.0332 ± 0.0015 | 0.0310 ± 0.0034 | 0.0197 ± 0.0024 | 0.00000 ± 0.00000 | 0.000 ± 0.000 |
| Push | MASQ-style | 0.1604 ± 0.0159 | 0.0795 ± 0.0015 | 0.0446 ± 0.0096 | 0.00095 ± 0.00165 | 0.130 ± 0.226 |
| Push | Ours | 0.1860 ± 0.0153 | 0.0646 ± 0.0091 | 0.0507 ± 0.0085 | 0.00000 ± 0.00000 | 0.000 ± 0.000 |
| Command change | MASQ-style | 0.0657 ± 0.0061 | 0.0336 ± 0.0022 | 0.0127 ± 0.0050 | 0.00417 ± 0.00722 | 0.130 ± 0.226 |
| Command change | Ours | 0.0550 ± 0.0018 | 0.0290 ± 0.0026 | 0.0193 ± 0.0025 | 0.00000 ± 0.00000 | 0.000 ± 0.000 |

| 场景 | Tracking 对比（从未舍入均值计算） |
| --- | --- |
| Nominal | Ours 比另一方法低 25.69% |
| Low friction | Ours 比另一方法低 29.45% |
| Push | MASQ-style 比另一方法低 13.77% |
| Command change | Ours 比另一方法低 16.32% |

在统一的 analytic-KL 训练协议下，相比 MASQ-style 四腿协作 MARL baseline，本文方法在三个场景中具有更低的速度跟踪误差，并在四个场景中具有更低的足端滑移；在本次评估窗口内未观察到跌倒。但 MASQ-style 在推力扰动下取得了更低的跟踪误差，并在四个场景中具有更低的 projected-gravity-x RMS，说明两种方法存在明确的性能取舍。

Foot slip 使用冻结实现的 gait stance mask，不是接触传感器定义的滑移。Projected-gravity-x RMS 是无量纲姿态代理指标，不是俯仰角 RMS。Fall freq. 分母为 512 × 1500 个 env-step；Fall env. 是至少发生一次跌倒的不同环境占比。零跌倒只限当前窗口；三种子结果不支持统计显著性声明。两种方法同时改变 agent 结构与奖励分配，不能单独归因于 zero-sum q_t。

## 2. 超参数 sensitivity

固定中心 `(q_scale, kappa, q_clip) = (0.0015, 0.20, 0.03)`，采用单因素扫描，其余参数保持默认：

| 参数 | 低值 | 默认 | 高值 |
| --- | ---: | ---: | ---: |
| q_scale | 0.00075 | 0.00150 | 0.00300 |
| kappa | 0.10 | 0.20 | 0.40 |
| q_clip | 0.015 | 0.030 | 0.060 |

三个维度共用中心，共 7 个独立配置 × 3 个训练种子。下表使用每个种子 iteration 3000 最后一条训练日志的 `reward`，再计算跨种子均值与样本标准差；不是最后 100 次迭代平均，也不是四场景评估 reward。相对默认统一计算为 `100 × (配置均值 − 默认均值) / 默认均值`。

| 配置 | Final training reward | Sample SD | 相对默认 |
| --- | ---: | ---: | ---: |
| C0 default | 59.445 | 0.063 | — |
| q_scale=0.00075 | 59.866 | 0.299 | +0.71% |
| q_scale=0.00300 | 57.800 | 0.112 | -2.77% |
| kappa=0.10 | 59.593 | 0.519 | +0.25% |
| kappa=0.40 | 58.041 | 0.716 | -2.36% |
| q_clip=0.015 | 59.445 | 0.063 | +0.00% |
| q_clip=0.060 | 59.445 | 0.063 | +0.00% |

原先 q_clip=0.015 的不完整统计已由三个最终训练记录补齐，得到 59.445 ± 0.063，替代早期的 59.454 / SD 不完整。逐种子数据、完整来源日志路径及 SHA256 见 [final_training_reward_per_seed.csv](../paper_artifacts/go2_20260915/tables/final_training_reward_per_seed.csv)。

这些训练 reward 来自不同奖励超参数，数值差异不能直接替代相同物理指标下的鲁棒性比较。完整四场景 sensitivity 见 [评估表](../paper_artifacts/go2_20260915/tables/hyperparameter_sensitivity.md)。

同一种子下 q_clip=0.015、0.030、0.060 的最终 checkpoint 完全相同，导出的 clipping 诊断为零。因此本扫描没有显示这三个阈值改变最终控制器；不能将平坦结果解释为裁剪机制有效或对所有阈值都不敏感。详见 [q_clip 审计说明](../paper_artifacts/go2_20260915/QCLIP_INTERPRETATION.md)。

## 数据与复现

- [实验总入口与源码快照说明](../paper_artifacts/go2_20260915/README.md)
- [主对比逐种子结果](../paper_artifacts/go2_20260915/tables/main_comparison_per_seed.csv)
- [训练 reward 汇总 CSV](../paper_artifacts/go2_20260915/tables/final_training_reward_summary.csv)
- [仿真复现说明](../paper_artifacts/go2_20260915/REPRODUCIBILITY.md) 与 [完整模型/原始数据归档](../paper_artifacts/go2_20260915/ARCHIVE_DOWNLOAD.md)

本次补充是已有实验的摘要与最后迭代 reward 提取，没有重训。新增 reward 表可在仓库根目录运行 `python paper_artifacts/go2_20260915/summarize_training_reward.py` 重建。原始日志位于完整归档；逐种子 CSV 记录其 SHA256，历史归档及其校验清单保持不变。
