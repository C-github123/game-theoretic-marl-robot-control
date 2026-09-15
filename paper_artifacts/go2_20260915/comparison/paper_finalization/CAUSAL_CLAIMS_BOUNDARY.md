相同 batch 可产生相反调度判断（MASQ-K s1 global minibatch 6）：analytic KL=0.0032249221088118，legacy proxy=0.0593980923295021；从 LR .001，实际增加至 .0015，proxy 影子判断降低至 .000666666667。新增 run 的实际 LR 轨迹、触底更新比例、首次离底已保存；最终 LR=1e-5 不代表全过程 LR=1e-5。影子决定不是 legacy 的历史或完整反事实轨迹。

MASQ Seed 1 对应正式训练的 nominal tracking .354192→.045169，33996 次负 roll 终止→0，支持调度器统计量是影响本配置训练结果的重要因素。不能认定唯一根因，不能推断任何 seed/初始条件都不再失败，不能分离同步 actor/critic LR 的影响。新组训练仍有 KL 尖峰，解析 KL 调度不是硬 trust region。

Nominal 方法差距从 0.135085879232 缩至 0.011688183851，描述性缩小 91.347590%；这不是“91.35% 的方法差异被调度器因果解释”。旧组为核验后复用、初始参数历史缺失、PhysX 不承诺跨运行 bitwise-equivalence。仅三训练 seeds 与一个评估 seed，没有强显著性或普遍失败率结论。

仅在各方法内部替换 adaptive LR 的输入统计量。MASQ 每腿 3D 求和后平均四腿/样本；Ours 每 role 12D 求和后平均两 role/样本；阈值及聚合不重标定，因此未证明整机器人 KL 约束等效。未计算严谨 routed 12D KL。原 timeout V(s_t) 近似保留。该方法对比不独立证明 zero-sum 的因果贡献。
