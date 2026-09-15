实际找到的是已有论文表格、英文结果片段与 Reviewer 回复；在任务仓库、workspace 的论文相关目录及 /data1/tmp 检索中未定位到本论文完整主稿或摘要源文件。一个无关 IsaacSim 截图目录无读取权限，不影响已定位论文片段；不声称全磁盘不存在主稿。未修改这些原文件。本目录为可直接替换/插入的冻结整合包，不能声称完整主稿已被编辑。

主比较采用 MASQ-K / Ours-K，三训练 seeds。旧 MASQ-L / Ours-L 进入实现敏感性分析。摘要、正文、结论和 Reviewer 中如果使用“四场景 tracking 都领先”、旧 .0648/.1999 nominal 数字、普遍安全或唯一根因表述，需用本包更新；未找到摘要原文，提供新摘要候选，不伪造逐行修改。旧 Ours 五-seed supplement 仍为 legacy，不与新三-seed数值合并。

旧 reward-allocation 的六组五-seed数据继续标记 legacy：Cooperative (0,0)、Same-sign (1,1)、One-sided (2,0)、Asymmetric (4/3,-2/3)、Proposed (1,-1)、Reversed (-1,1)。保留原 Proposed 行及其匹配 comparator，不把新 Ours 填进去。旧结论本来就没有支持 strict zero-sum 的独立普遍收益；控制器对两方法均有明显影响，因此不能假定该消融结论自动推广至 analytic。

若投稿只主张“analytic 协议下与 MASQ-style 的经验比较，并另报 legacy 消融”，现有结果足以支持本文所限定的描述性结论，无必需追加训练。若主张“analytic 下严格 zero-sum cancellation 有独立收益”，必要且最小的新增对照是 Ours Asymmetric (4/3,-2/3) + analytic_kl_v1，匹配现有 Ours-K seeds 1/2/3、预算、最终 checkpoint 与四场景协议；原配置中该对照匹配 |a|+|b|=2 与 a-b=2，只改变 a+b 是否为0。此项尚未执行；当前不能写出该因果结论。

若另主张“加入 q 分配相对完全 cooperative 有收益”，需独立的 Ours Cooperative (0,0) + analytic 对照；它检验有无分配，不能替代 Asymmetric 来隔离严格 cancellation。只有进一步主张符号方向、role 单侧分配等性质，才分别需要 Reversed 或 One-sided；不笼统要求重跑全部六组或其他 baseline。以上均为结论成立的条件说明，本轮不执行任何补充训练/仿真。

表格术语还需纠正：旧片段把 projected-gravity-x RMS 写成 pitch RMS/rad，或把条件首次阈值进入写成 settling；在论文整合副本改名称与单位，原数据值不改。旧 observed length 不作为独立于跌倒计数的另一项安全证据。

| path | action |
| --- | --- |
| /data1/tmp/masq_style_paper_20260907_031200/paper_finalization/main_results.tex | Replace main comparison with both analytic groups; retain old table as legacy sensitivity. |
| /data1/tmp/masq_style_paper_20260907_031200/paper_finalization/robustness_results.tex | Replace matched method robustness comparison using analytic event counts and conditional times. |
| /data1/tmp/masq_style_paper_20260907_031200/paper_finalization/results_analysis.md | Replace four-scenario tracking superiority and old numbers; disclose trade-offs. |
| /data1/tmp/masq_style_paper_20260907_031200/paper_finalization/reviewer2_response.md | Replace legacy all-four-scenario tracking claim with the new transparent response. |
| /data1/tmp/masq_style_paper_20260907_031200/paper/main_results.tex | Older duplicate: legacy only; do not present as current analytic main table. |
| /data1/tmp/masq_style_paper_20260907_031200/paper/reviewer2_response.md | Older duplicate: replace if used in submission. |
| /data/xiuze_xia/jingwen/paper_finalization_staging/main_results.tex | Staging duplicate: legacy; do not mix with new Ours. |
| /data1/tmp/xiuze_xia/game-theoretic-marl-robot-control/reward_allocation_full_20260827_211633/final_analysis_v3/paper_main_table.tex | Keep five-seed allocation data legacy; do not replace Proposed row. Fix pitch-angle / sustained-settling terminology in any future manuscript copy. |
| /data1/tmp/xiuze_xia/game-theoretic-marl-robot-control/reward_allocation_full_20260827_211633/final_analysis_v3/paper_primary_comparison_table.tex | Keep Proposed versus Asymmetric five-seed contrast legacy. |
| /data1/tmp/xiuze_xia/game-theoretic-marl-robot-control/reward_allocation_full_20260827_211633/final_analysis_v3/paper_results_en.md | Keep scope legacy; no independent strict-zero-sum benefit established. Do not port inference to analytic. |
| /data1/tmp/xiuze_xia/game-theoretic-marl-robot-control/reward_allocation_full_20260827_211633/final_analysis_v3/paper_experiment_revision_en.md | Keep six allocation coefficient pairs and five-seed protocol legacy. |
| /data1/tmp/xiuze_xia/game-theoretic-marl-robot-control/reward_allocation_full_20260827_211633/additional_baselines_v1/final_analysis/paper_baselines_main_table.tex | Old baseline panel remains legacy, including its matching Ours row. |
| /data1/tmp/xiuze_xia/game-theoretic-marl-robot-control/reward_allocation_full_20260827_211633/additional_baselines_v1/final_analysis/reviewer_response_baselines_en.md | Keep legacy scope; update cross-references if combined with analytic main comparison. |
