# 论文写作说明

## 主实验选用

选用 2026-09-07 的统一 analytic-KL 三种子主对比，保留全部种子。旧版 sampled-log-ratio 控制器结果不混入主表。MASQ-style 四腿共享 actor + 全局 critic + team reward，满足四腿 agent、每腿 3D、全机 12D、完整状态加 leg identity、无 zero-sum q_t 的定义。

建议正文表述：

> 在统一的 analytic-KL 训练协议下，相比 MASQ-style 四腿协作 MARL baseline，本文方法在三个场景中具有更低的速度跟踪误差，并在四个场景中具有更低的足端滑移；在本次评估窗口内，本文方法未观察到跌倒。但 MASQ-style 在推力扰动下取得了更低的跟踪误差，并在四个场景中具有更低的 projected-gravity-x RMS，说明两种方法存在明确的性能取舍。

这些是三种子均值的描述性比较，不写“显著优于”或“全面占优”。不能由此单独证明 zero-sum 奖励分配的因果作用，因为两者 agent 结构、actor/critic 结构和奖励方式同时不同。

## 指标

- Tracking error：平面速度误差的 L2 范数，跨环境和测量步平均。
- Foot slip：按冻结代码使用 gait stance mask 的足端平面速度平均；不要改称接触传感器判定的滑移。
- Projected-gravity-x RMS：无量纲重力投影分量 RMS，不是俯仰角 RMS，也不是 roll RMS。
- Fall-event frequency (%)：fall event 数 / (512 × 1500) × 100。
- Fallen-environment (%)：至少出现一次 fall 的不同环境数 / 512 × 100。
- 恢复/指令首次进入阈值时间只对成功事件计算，须连同成功、失败和截尾事件数展示。command first-threshold-entry 不要求持续满足阈值，并保留双方一致的一步 observation 刷新延迟。

## 超参数 sensitivity

采用单因素扫描，每次仅改变 q_scale、kappa 或 q_clip 中的一个。三个维度共用同一中心，因此是 7 组配置，不是 9 组独立训练，更不是 27 组全因子。

q_preclip = ramp(iteration) × q_scale × (s_prog_bar − kappa × s_pose_bar)

q_postclip = clamp(q_preclip, −q_clip, +q_clip)

完整结果见 `tables/hyperparameter_sensitivity.md`。本次新增的是对已有最终模型的评估，没有重新训练或挑选更好的 checkpoint。中心复用既有 Ours-K 的 12 次评估。误差条为三个训练种子的样本标准差，不是 512 个并行环境的标准误。

## 排版

LaTeX 表需要 booktabs。长 sensitivity 表可按参数或场景拆分；使用 PDF 图排版。主对比英文段落、事件表和图见 `comparison/paper_finalization/`。其中 controller_sensitivity 是历史 KL 控制器敏感性，不是本次 q_scale / kappa / q_clip 扫描，二者不要混用。

## q_clip 结果边界

三个 q_clip 设置在同一种子下的最终 checkpoint 完全相同，已导出的 clipping 指标均为零。必须连同 `QCLIP_INTERPRETATION.md` 和 `sensitivity/audit/qclip_identity_audit.json` 一起解释，不能据此声称裁剪机制有效。
