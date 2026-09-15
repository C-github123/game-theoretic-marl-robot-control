本轮仅离线整合；未训练、未仿真、未选 checkpoint。主表为 analytic-KL 三 seed 全四场景；四组完整结果为实现敏感性附表。统计使用未舍入原始结果，SD ddof=1。差值=后者−前者；比例列用百分点，连续指标相对差=100×差值/前者均值。零分母不计算相对差。事件总数汇总三个 seeds 但不是独立训练重复。

相同 batch 可产生相反调度判断（MASQ-K s1 global minibatch 6）：analytic KL=0.0032249221088118，legacy proxy=0.0593980923295021；从 LR .001，实际增加至 .0015，proxy 影子判断降低至 .000666666667。新增 run 的实际 LR 轨迹、触底更新比例、首次离底已保存；最终 LR=1e-5 不代表全过程 LR=1e-5。影子决定不是 legacy 的历史或完整反事实轨迹。

MASQ Seed 1 对应正式训练的 nominal tracking .354192→.045169，33996 次负 roll 终止→0，支持调度器统计量是影响本配置训练结果的重要因素。不能认定唯一根因，不能推断任何 seed/初始条件都不再失败，不能分离同步 actor/critic LR 的影响。新组训练仍有 KL 尖峰，解析 KL 调度不是硬 trust region。

Nominal 方法差距从 0.135085879232 缩至 0.011688183851，描述性缩小 91.347590%；这不是“91.35% 的方法差异被调度器因果解释”。旧组为核验后复用、初始参数历史缺失、PhysX 不承诺跨运行 bitwise-equivalence。仅三训练 seeds 与一个评估 seed，没有强显著性或普遍失败率结论。

仅在各方法内部替换 adaptive LR 的输入统计量。MASQ 每腿 3D 求和后平均四腿/样本；Ours 每 role 12D 求和后平均两 role/样本；阈值及聚合不重标定，因此未证明整机器人 KL 约束等效。未计算严谨 routed 12D KL。原 timeout V(s_t) 近似保留。该方法对比不独立证明 zero-sum 的因果贡献。

四场景失败均集中于相同的环境 ID 24、135，合计 2/512=0.390625%。全程事件数分别为 22、97、22、96，全部保留。两环境的首次失败均为第 6、7 个 measured step（约 0.12、0.14 秒）。每场景只有 2 次首次片段失败，其余为 reset 后再次失败；不是 22/97/22/96 个独立失败环境条件。

Push 首次施加在 zero-based step 100，即事件表第 101 步。20 次跌倒在此之前，2 次在之后（环境 24，第 106、122 步）。唯一失败的 push 恢复事件从 101 到 106 步；122 步的跌倒仍计入全程总数，但不是另一次失败恢复事件。Nominal 对应的晚两次跌倒在 106、121 步；这种相似不能证明 push 没有影响，也不能把 push 场景全部 22 次跌倒解释为 push 导致。

Command 首次切换在 zero-based step 50，即事件表第 51 步。首次失败都早于切换；后续事件的时间分类见下表。后续跌倒与切换时间重叠不等于切换是其原因。所有启动、重启和扰动后的跌倒仍保留在正式总数。

配置中 base 初始位置 z=0.42、quaternion=(0,0,0,1)，joint 默认角与 domain randomization 开关在四场景相同；randomize_friction=False、randomize_base_mass=False、observation noise=False。Nominal/push/command 地面静/动摩擦为 1/1；low-friction 为 0.35/0.30，所以四场景摩擦并非全部相同。保存的 robot shape friction 回读仅针对 env 0，不能冒称逐环境 24/135 的实际摩擦回读。没有证据将两环境解释为抽到特殊摩擦/质量随机化桶。

源码 reset_idx 调用 _reset_dofs 和 _reset_root_states，每次重新采样 joint default×Uniform(0.5,1.5)，以及六维基座速度 Uniform(-0.5,0.5)。固定地面和已创建 actor 属性不在该 reset 路径重新随机化；但关节和速度不是固定不变的初始扰动。相同 evaluation seed 与相同配置不足以证明失败环境实际初始样本逐值相同：详细 reset 前日志仅覆盖环境 0–15，未覆盖 24、135；未保存它们的完整初始 joint/root 状态或每次 reset RNG 快照。不进行仿真重放，因此这些值无法从现有记录确认。

结论限于：残余失败集中在本次评估同一小部分环境轨迹上，区别于 legacy Seed 1 全部 512 环境启动失败。不能确定哪个具体初始状态分量导致失败，不能据此断言两个环境对应跨场景完全相同的物理初始条件，也不能因只涉及两个环境而忽略反复失败。

原因计数与逐环境事件不可混同：nominal 总计 19 次正 roll、3 次 contact、0 次负 roll、0 次 pitch，但没有逐事件完整 signed-state 记录用于把每次原因精确分配到 env 24 或 135。projected-gravity-x RMS 不是 roll RMS，不能用于替代该缺失。

实际找到的是已有论文表格、英文结果片段与 Reviewer 回复；在任务仓库、workspace 的论文相关目录及 /data1/tmp 检索中未定位到本论文完整主稿或摘要源文件。一个无关 IsaacSim 截图目录无读取权限，不影响已定位论文片段；不声称全磁盘不存在主稿。未修改这些原文件。本目录为可直接替换/插入的冻结整合包，不能声称完整主稿已被编辑。

主比较采用 MASQ-K / Ours-K，三训练 seeds。旧 MASQ-L / Ours-L 进入实现敏感性分析。摘要、正文、结论和 Reviewer 中如果使用“四场景 tracking 都领先”、旧 .0648/.1999 nominal 数字、普遍安全或唯一根因表述，需用本包更新；未找到摘要原文，提供新摘要候选，不伪造逐行修改。旧 Ours 五-seed supplement 仍为 legacy，不与新三-seed数值合并。

旧 reward-allocation 的六组五-seed数据继续标记 legacy：Cooperative (0,0)、Same-sign (1,1)、One-sided (2,0)、Asymmetric (4/3,-2/3)、Proposed (1,-1)、Reversed (-1,1)。保留原 Proposed 行及其匹配 comparator，不把新 Ours 填进去。旧结论本来就没有支持 strict zero-sum 的独立普遍收益；控制器对两方法均有明显影响，因此不能假定该消融结论自动推广至 analytic。

若投稿只主张“analytic 协议下与 MASQ-style 的经验比较，并另报 legacy 消融”，现有结果足以支持本文所限定的描述性结论，无必需追加训练。若主张“analytic 下严格 zero-sum cancellation 有独立收益”，必要且最小的新增对照是 Ours Asymmetric (4/3,-2/3) + analytic_kl_v1，匹配现有 Ours-K seeds 1/2/3、预算、最终 checkpoint 与四场景协议；原配置中该对照匹配 |a|+|b|=2 与 a-b=2，只改变 a+b 是否为0。此项尚未执行；当前不能写出该因果结论。

若另主张“加入 q 分配相对完全 cooperative 有收益”，需独立的 Ours Cooperative (0,0) + analytic 对照；它检验有无分配，不能替代 Asymmetric 来隔离严格 cancellation。只有进一步主张符号方向、role 单侧分配等性质，才分别需要 Reversed 或 One-sided；不笼统要求重跑全部六组或其他 baseline。以上均为结论成立的条件说明，本轮不执行任何补充训练/仿真。

表格术语还需纠正：旧片段把 projected-gravity-x RMS 写成 pitch RMS/rad，或把条件首次阈值进入写成 settling；在论文整合副本改名称与单位，原数据值不改。旧 observed length 不作为独立于跌倒计数的另一项安全证据。
