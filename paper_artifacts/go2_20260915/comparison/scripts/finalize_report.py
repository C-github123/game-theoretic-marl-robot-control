"""Post-analysis presentation and artifact audit; never imports a training module."""
import csv, hashlib, json, sys, time
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R = Path(sys.argv[1])
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8*1024*1024), b''): h.update(b)
    return h.hexdigest()
def write_json(p, x): p.write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
def md(d):
    def v(x): return f'{x:.6f}' if isinstance(x, float) else str(x)
    return '| '+' | '.join(d.columns)+' |\n| '+' | '.join(['---']*len(d.columns))+' |\n'+'\n'.join('| '+' | '.join(map(v,row))+' |' for row in d.itertuples(index=False,name=None))+'\n'

df = pd.read_csv(R/'tables/per_seed_all_scenarios.csv')
tr = pd.read_csv(R/'tables/all_training_curves.csv')
modes=['legacy_abs_logratio_v1','analytic_kl_v1']
# The old log plot extended a clipped SD band to 1e-12, outside the LR range.
# Redraw within the real controller bounds, explicitly label the band truncation.
fig, axs = plt.subplots(1,2,figsize=(13,4),sharey=True)
for ax,method in zip(axs,['masq','ours']):
    for mode,color in zip(modes,['#777777','#1867ad']):
        d=tr[(tr.method==method)&(tr.controller==mode)]
        pv=d.pivot(index='iteration',columns='seed',values='learning_rate_end').sort_index()
        assert pv.min().min()>=1e-5-1e-15 and pv.max().max()<=1e-2+1e-15
        for seed in [1,2,3]: ax.plot(pv.index,pv[seed],color=color,alpha=.28,lw=.65)
        mean=pv.mean(axis=1);sd=pv.std(axis=1,ddof=1)
        ax.plot(pv.index,mean,color=color,label=mode,lw=1.2)
        ax.fill_between(pv.index,(mean-sd).clip(lower=1e-5),(mean+sd).clip(upper=1e-2),color=color,alpha=.13)
    ax.set_yscale('log');ax.set_ylim(8e-6,1.2e-2);ax.set_title(method.upper())
    ax.set_xlabel('Iteration (98304 transitions/iteration)');ax.grid(alpha=.2)
axs[0].set_ylabel('Actual end-of-iteration learning rate');axs[1].legend(fontsize=8)
fig.suptitle('Unsmoothed mean +/- sample SD (3 seeds); thin lines: seeds; SD band truncated at LR bounds',fontsize=10)
fig.tight_layout(rect=(0,0,1,.95))
for ext in ['png','pdf']:fig.savefig(R/'figures'/('learning_rate_end.'+ext),dpi=180)
plt.close(fig)

# A log-ratio SD band crossing zero is not representable on a log axis.
# Show the actual seed curves and arithmetic mean instead of an arbitrary floor.
fig,axs=plt.subplots(1,2,figsize=(13,4),sharey=True)
for ax,method in zip(axs,['masq','ours']):
    for mode,color in zip(modes,['#777777','#1867ad']):
        d=tr[(tr.method==method)&(tr.controller==mode)]
        pv=d.pivot(index='iteration',columns='seed',values='proxy').sort_index().rolling(25,min_periods=1).mean()
        for seed in [1,2,3]:ax.plot(pv.index,pv[seed],color=color,alpha=.35,lw=.7)
        ax.plot(pv.index,pv.mean(axis=1),color=color,label=mode,lw=1.2)
    ax.set_yscale('log');ax.set_title(method.upper());ax.set_xlabel('Iteration (98304 transitions/iteration)');ax.grid(alpha=.2)
axs[0].set_ylabel('Absolute sampled log-ratio proxy');axs[1].legend(fontsize=8)
fig.suptitle('25-iteration rolling means; thick lines: mean of 3 seeds; thin lines: individual seeds; no SD band',fontsize=10)
fig.tight_layout(rect=(0,0,1,.95))
for ext in ['png','pdf']:fig.savefig(R/'figures'/('proxy.'+ext),dpi=180)
plt.close(fig)

findings='''本轮实际完成了六个新增解析 KL 正式训练及 24 次正式评估；复用六个 legacy 训练和对应 24 次既有评估。全部最终模型固定为累计 3000 轮。离线验证包含 24 个分布案例与 2 个原 storage generator 的 RNG/索引等价检查，不包含 smoke 或额外训练。每个新增 run 保存 60000 条真实 minibatch 记录和 3000 条训练诊断。

A. MASQ 换用解析 KL 后，三个种子在全部四场景的平均 tracking error 均降低。Seed 1 nominal 的 tracking 从 0.354192 降到 0.045169，33996 次负 roll 终止变为 0；含截尾片段的平均观察长度从 22.267970 到 1500 步，旧组 512 个环境全部曾跌倒，新组没有观察到跌倒。旧组首次失败中位时间 0.42 秒，新组在 30 秒观察终点右截尾，不能把 30 秒当作失败时间。Seed 1 新模型四场景均为 0 次跌倒。

Seed 2 并未全面改善：按 nominal / low_friction / push / command 顺序，跌倒事件从 1 / 0 / 17 / 1 增加到 22 / 97 / 22 / 96。新组每个场景均有 2/512 个环境至少跌倒一次，事件数包含反复跌倒。Nominal 为 19 次正 roll、3 次 contact、0 次负 roll、0 次 pitch；首次失败在 0.12 秒，失败环境首次失败中位时间约 0.13 秒。不能将消失的负 roll 问题等同于所有启动失败都消失。

Seed 3 新组四场景均为 0 次跌倒，旧组 push 的 2 次降到 0；但 command 条件首次阈值进入时间从 0.024833 增大至 0.111218 秒，两个控制器的该 seed 均有 14848 个成功事件。这是实际事件指标退化，不能用更低整体 tracking 掩盖。MASQ 三 seed 的该条件时间均增大；group mean 从 0.030169 到 0.066049 秒，而旧 Seed 1 仅有 1 个成功事件，旧组条件时间还存在严重选择效应。

B. Ours 四场景平均 tracking 为 0.064801 / 0.064956 / 0.208118 / 0.075379 → 0.033814 / 0.033223 / 0.185988 / 0.054986。各 seed 四场景均改善 tracking。新组三 seed 四场景全部 0 次跌倒；旧 push 三 seed 的 377 / 180 / 413 次降为 0 / 0 / 0。Foot slip 四场景均改善，但 nominal / low_friction / command 的 gravity proxy RMS 从 0.013920 / 0.013891 / 0.015066 增大到 0.019616 / 0.019747 / 0.019293；push 则从 0.068692 降到 0.050733。不能称所有指标都改善。

C. Legacy 下 Ours 四场景的平均 tracking、slip、gravity proxy RMS 都低于 MASQ，且平均跌倒频率较低。不过 push 中 Ours 的三 seed 均有较多跌倒，MASQ Seed 2、3 的跌倒数反而更少；MASQ 组均值受 Seed 1 大量启动失败影响，必须保留逐 seed 表。

D. 两方均采用解析 KL 后，Ours 在 nominal / low_friction / command 的 tracking 与四场景 slip 更低，并且全部 12 次评估无跌倒。MASQ 在 push 的平均 tracking 更低（0.160382 vs 0.185988），四场景 gravity proxy RMS 也均更低。因此原来的优势范围缩小，不能延用全指标领先的表述。Nominal tracking 的 Ours 优势差值由 legacy 的 0.135086 缩小至 analytic 的 0.011688。Push 条件恢复时间 MASQ 为 0.284745±0.010443 秒、Ours 为 0.294020±0.031282 秒；MASQ 成功事件总数 21503/21504，Ours 为 21504/21504，均无截尾。三个 seeds 的描述性差异不作强显著性解释。

真实调度证据：MASQ Seed 1 第 6 个全局 minibatch，解析 KL=0.003224922108811802、proxy=0.059398092329502106；同一 lr_before=0.001，实际解析控制器增加到 0.0015，proxy 影子判断则会降低到 0.0006666666666666666。六个新 run 的不同判断比例约为 MASQ 47.683%、39.082%、41.553%，Ours 85.568%、86.115%、86.173%。这些是解析训练轨迹上的同 batch 对照，不能冒充 legacy 的完整反事实训练轨迹。真实 LR 曲线也与 legacy 迭代末始终 1e-5 的记录不同。所有新组都曾触底；MASQ Seed 1、2 最终仍为 1e-5，不应宣称修正意味着 LR 永远较高。严格上下限可能让不同分支得到同一个实际 LR，相关比例另列于 scheduler_summary.csv。

因果解释：控制器输入统计量的替换确实改变了实际 LR 轨迹，并与本配置下最终结果的改变相一致，支持它是影响 Seed 1 学习结果的重要因素。本实验不证明它是唯一根因，也不证明恢复的具体机制必然是探索、critic 拟合或某个 std 维度。Actor/critic LR 继续同步，无法分离各自贡献。解析 KL 不构成硬 trust region：MASQ 仍出现显著 KL 尖峰和训练期负 roll 事件，且 Seed 2 最终仍有启动失败；不能声称修正消除了全部不稳定性。新组日志可检验自身早期负 roll 的变化，但 legacy 没有训练期 signed-roll 历史，不能给出同口径旧新训练事件降幅。

历史初始化参数状态未保存、GPU PhysX 不承诺跨运行 bitwise-equivalence，且旧组为审计后复用，均限制因果解释强度。只有 3 个训练 seed 和 1 个评估 seed；512 并行环境不是 512 次独立训练。MASQ 每腿 3D、Ours 每 role 12D 保留原阈值，公式统一不等于整机器人 KL 约束一致。未把 Ours 两个 role KL 之和冒充实际 routed 12D 动作 KL；该量仍未严谨计算。timeout 的 gamma V(s_t) 近似保持原样。
'''
(R/'CAUSAL_INTERPRETATION.md').write_text(findings)
report=R/'FORMAL_RESULTS_REPORT.md'
base=report.read_text().split('\n<!-- FINAL_REVIEW -->')[0]
perseed=df[['method','controller_mode','training_seed','scenario','tracking_error','foot_slip','gravity_proxy_rms','fall_count','fall_frequency_percent','fallen_environment_percent','mean_observed_length_steps']]
extra='\n<!-- FINAL_REVIEW -->\n\n审阅后的实际结论：\n\n'+findings+'\n完整逐 seed 公共指标（未筛除失败）：\n\n'+md(perseed)
training_rows=[]
for method in ['masq','ours']:
    for seed in [1,2,3]:
        p=R/'checkpoints'/f'{method}_analytic_kl_s{seed}_3000'
        diagnostics=[json.loads(l) for l in open(p/'training_diagnostics.jsonl')]
        maximum=max(diagnostics,key=lambda x:x['analytic_kl_mean'])
        training_rows.append({'method':method,'seed':seed,'early_negative_roll_first_100_iterations':int(sum(x['termination']['early_negative_roll_count'] for x in diagnostics[:100])),'early_negative_roll_last_100_iterations':int(sum(x['termination']['early_negative_roll_count'] for x in diagnostics[-100:])),'maximum_iteration_mean_analytic_kl':maximum['analytic_kl_mean'],'maximum_at_iteration':maximum['iteration']})
training=pd.DataFrame(training_rows);training.to_csv(R/'tables/training_stability_summary.csv',index=False)
extra+='\n新组训练期补充诊断：early negative roll 指 episode_length<25 时负 roll 终止。前/后各 100 轮拥有相同 env-step 预算，但受训练状态与重置影响，不能解释为独立事件概率。最大 KL 为实际 20 minibatch 的迭代均值，不是图中平滑峰值；finite 不代表小 KL。\n\n'+md(training)
extra+='\n图表：figures/episode_length.{png,pdf}、learning_rate_end.{png,pdf}、proxy.{png,pdf}、analytic_kl_and_negative_roll.{png,pdf}。除 LR 外采用 25 轮滑动均值，仅用于可视化；所有原始逐轮数值保留在 tables/all_training_curves.csv。LR 的 SD 阴影截于实际上下限，不将统计阴影误作可执行 LR。episode length 的 mean−SD 可能低于零，那是描述性带边界，不是负的实际 episode。Proxy 使用对数轴并展示逐 seed 与算术均值，不绘制跨越零的 SD 阴影，也不人为给该阴影添加数值下限。\n'
report.write_text(base+extra)
paper=R/'PAPER_IMPACT.md'
paper.write_text(paper.read_text().split('\n<!-- FINAL_REVIEW -->')[0]+'\n<!-- FINAL_REVIEW -->\n\n实际主表结论需要调整：analytic 下 Ours 在三个场景的 tracking、全部场景 slip 和观测跌倒稳定性更好，但 MASQ 的 push tracking 和四场景 gravity proxy RMS 更低。保留 MASQ Seed 2 的新增失败、Seed 3 的 command 条件时间退化，以及 Ours 非 push 场景 gravity proxy RMS 退化。不得继续表述为所有指标一致领先。条件时间必须伴随事件数量，特别是 legacy MASQ Seed 1 command 仅 1 次成功。\n')

# Verify completed artifacts independently of the status flags.
checked=[]
for method in ['masq','ours']:
    for seed in [1,2,3]:
        p=R/'checkpoints'/f'{method}_analytic_kl_s{seed}_3000'
        v=json.loads((p/'checkpoint_verification.json').read_text())
        assert v['status']=='PASS' and v['iteration']==3000 and v['scheduler_rows']==60000
        assert all(x==[60000] for x in v['optimizer_steps'].values())
        assert sha(p/'model_3000.pt')==v['checkpoint_sha256']
        for scenario in ['nominal','low_friction','push_disturbance','command_change']:
            q=R/'eval'/f'{method}_analytic_kl_v1'/f'seed_{seed}'/scenario
            z=json.loads((q/'validation.json').read_text())
            assert z['status']=='PASS' and z['checkpoint_sha256']==v['checkpoint_sha256']
            assert sha(q/'scenario_result.json')==z['result_sha256']
            checked.append(str(q.relative_to(R)))
inventory=json.loads((R/'audit/checkpoint_inventory.json').read_text())
assert all(sha(R/x['path'])==x['sha256'] for x in inventory)
write_json(R/'audit/final_review.json',{'complete':True,'new_checkpoints_verified':6,'new_evaluations_verified':len(checked),'saved_checkpoint_hashes_verified':len(inventory),'comparison_rows':len(df),'scheduler_rows_total':360000,'diagnostic_rows_total':18000,'figures_visually_reviewed':['episode_length','learning_rate_end','analytic_kl_and_negative_roll'],'presentation_change':'LR SD band displayed only within real LR bounds; no raw data changes','analysis_reproduction':['scripts/analyze.py ROOT','scripts/finalize_report.py ROOT'],'reviewed_at_unix':time.time()})
# Managers have exited; STATUS monitor stops once FINAL_STATUS.complete is true.
excluded={'OUTPUT_MANIFEST.json','STATUS.json','FINAL_STATUS.json'}
manifest={str(p.relative_to(R)):sha(p) for p in R.rglob('*') if p.is_file() and p.suffix!='.pt' and p.name not in excluded}
write_json(R/'OUTPUT_MANIFEST.json',manifest)
assert all(sha(R/p)==h for p,h in manifest.items())
print('Final report, plots and sealed manifest verified:',len(manifest),'files;',len(inventory),'checkpoint tensors')
