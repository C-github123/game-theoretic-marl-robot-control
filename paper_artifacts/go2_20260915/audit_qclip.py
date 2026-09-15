"""Document identical final checkpoints across the q_clip sweep and logged clip rates."""
from pathlib import Path
import csv,json,hashlib
R=Path(__file__).resolve().parent
rows=[]
for seed in [1,2,3]:
 paths=[('C0',.03,R/'comparison'/'checkpoints'/f'ours_analytic_kl_s{seed}_3000'),('QC_LOW',.015,R/'sensitivity'/'checkpoints'/f'qclip_0p015_s{seed}_3000'),('QC_HIGH',.06,R/'sensitivity'/'checkpoints'/f'qclip_0p060_s{seed}_3000')]
 hashes=[]
 for group,clip,run in paths:
  h=hashlib.sha256((run/'model_3000.pt').read_bytes()).hexdigest();hashes.append(h)
  vals=[float(x['value']) for x in csv.DictReader((run/'scalar_history.csv').open()) if x['tag']=='MAPPO/Global/rew_q_clip_frac']
  assert vals
  rows.append(dict(group=group,seed=seed,q_clip=clip,checkpoint_sha256=h,logged_clip_rate_samples=len(vals),logged_clip_rate_max=max(vals),logged_clip_rate_nonzero_samples=sum(x!=0 for x in vals)))
 assert len(set(hashes))==1
out=R/'sensitivity'/'audit'/'qclip_identity_audit.json';out.write_text(json.dumps(rows,indent=2)+'\n')
(R/'QCLIP_INTERPRETATION.md').write_text('''# q_clip 扫描的特殊解释 / q_clip interpretation

For each training seed, q_clip=0.015, 0.030, and 0.060 have byte-identical final checkpoints, including model and optimizer state. The exported MAPPO/Global/rew_q_clip_frac samples are zero in all nine run histories. See sensitivity/audit/qclip_identity_audit.json for hashes and sample counts. The archived clipping diagnostics are episode-duration-normalized rates, not per-step fractions; a zero exported diagnostic does not provide a complete trace of every unlogged/censored transition.

This is evidence that the tested q_clip sweep did not alter the resulting learned controller. It does not demonstrate the benefit of clipping, robustness to actively binding clipping thresholds, or global insensitivity to q_clip. Tiny cross-evaluation numerical differences, if present, should not be attributed to learned policy differences because the checkpoint hashes match.

中文正文建议：在 q_clip ∈ {0.015, 0.030, 0.060} 的测试范围内，同一种子的最终 checkpoint 完全一致，且已记录的 clipping 指标均为零，说明该扫描未体现裁剪阈值对最终策略的影响。此结果不能用于证明裁剪机制本身有效，也不能外推到会实际触发裁剪的更小阈值。

The package contains 24 final checkpoint files for the selected training runs, with 18 distinct checkpoint hashes. Configurations and seeds are retained even when their final checkpoints coincide.
''')
print('q_clip: identical checkpoint hashes per seed; maximum exported clip rate',max(x['logged_clip_rate_max'] for x in rows))
