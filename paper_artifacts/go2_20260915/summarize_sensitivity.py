"""Write a descriptive sensitivity discussion from validated summary values."""
from pathlib import Path
import pandas as pd
R=Path(__file__).resolve().parent
f=pd.read_csv(R/'tables/hyperparameter_sensitivity_summary.csv')
rows=['# 超参数 sensitivity 结果说明','', '7 组单因素配置，每组训练种子 1/2/3；以下范围比较跨种子均值，不表示统计显著性。中心 C0 固定为 (0.0015, 0.20, 0.03)，没有依据评估结果重新选择中心。','', '| 场景 | 跟踪误差均值范围 | C0 跟踪误差 | 足端滑移均值范围 | C0 足端滑移 |','|---|---:|---:|---:|---:|']
for sc,x in f.groupby('scenario',sort=False):
 c=x[x.group=='C0'].iloc[0]
 rows.append(f"| {sc} | {x.tracking_error_mean.min():.6f}–{x.tracking_error_mean.max():.6f} | {c.tracking_error_mean:.6f} | {x.foot_slip_mean.min():.6f}–{x.foot_slip_mean.max():.6f} | {c.foot_slip_mean:.6f} |")
p=pd.read_csv(R/'tables/hyperparameter_sensitivity_per_seed.csv');falls=p[p.fall_event_count>0]
rows+=['','## 跌倒与解释边界','',f'84 个配置/种子/场景组合中，{len(falls)} 个至少观察到一次跌倒，总计 {int(p.fall_event_count.sum())} 次 fall events。每个组合观察 512 个环境 × 1500 步；零事件仅限该观察窗口。','']
if len(falls):
 rows+=['| 配置 | 种子 | 场景 | Fall events |','|---|---:|---|---:|']
 for x in falls.itertuples():rows.append(f'| {x.group} | {x.training_seed} | {x.scenario} | {x.fall_event_count} |')
rows+=['','q_clip 三个设置的同种子最终 checkpoint 完全一致，导出的 clipping 指标均为零。参见 QCLIP_INTERPRETATION.md，不能将平坦曲线写成裁剪机制有效的证据。','','正文建议结合完整表格讨论各参数的表现范围和场景取舍；仅三种子、单一评估随机种子，不能据此断言参数不敏感、中心全局最优或改善具有统计显著性。q_clip 日志的 duration-normalized clip-hit rate 不等于逐步 clipping fraction。','']
(R/'SENSITIVITY_RESULTS_zh.md').write_text('\n'.join(rows))
print('\n'.join(rows[:10]))
