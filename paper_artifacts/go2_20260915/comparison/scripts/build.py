from pathlib import Path
import hashlib,json,shutil,difflib
W=Path('/data/xiuze_xia/jingwen/kl_controlled_work')
R=Path('/data1/tmp/masq_ours_kl_controlled_20260907_212446')
M=Path('/data1/tmp/masq_style_paper_20260907_031200')
S=M/'source_snapshot/repair_1788722268'
P=Path('/data/xiuze_xia/jingwen/unitree_rl_gym/github_release/game-theoretic-marl-robot-control')
PR=P/'runs/reward_allocation_full_20260827_211633'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def js(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2)+'\n')
R.mkdir(exist_ok=False)
for d in ['scripts','configs','audit','logs','checkpoints','eval','tables','figures','paper']: (R/d).mkdir()
shutil.copy2(W/'build.py',R/'scripts/build.py')
shutil.copy2('/home/xiuze_xia/.codex/attachments/5e674983-4fe6-4b08-a5fd-fe23a047c4f2/pasted-text.txt',R/'user_request.txt')
audit={}
for method,src in [('masq',S),('ours',P)]:
 dst=R/'source_snapshot'/method
 files=json.loads((S/'SHA256.json').read_text()) if method=='masq' else {line.split(None,1)[1]:line.split()[0] for line in (PR/'source_snapshot/training_source_sha256.tsv').read_text().splitlines()}
 checks=[]
 for rel,h in files.items():
  p=src/rel
  checks.append({'path':str(p),'expected':h,'actual':sha(p) if p.exists() else None,'training_core':rel.startswith(('legged_gym/','rsl_rl_marl/','resources/'))})
  if checks[-1]['training_core']:assert checks[-1]['actual']==h,(method,rel,checks[-1])
 for folder in ['legged_gym','rsl_rl_marl','resources','scripts','configs']:
  if (src/folder).exists():shutil.copytree(src/folder,dst/folder,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
 audit[method]=checks
 # Only storage generator changes; all other runtime instrumentation resides in dedicated controller module.
 rel='rsl_rl_marl/storage/'+('masq_rollout_storage.py' if method=='masq' else 'multi_agent_rollout_storage.py')
 p=dst/rel;old=p.read_text();new=old.replace('                yield {','                yield {\n                    **({"old_means": {a: t.flatten(0, 1)[batch_idx] for a, t in self.old_means.items()},\n                        "old_stds": {a: t.flatten(0, 1)[batch_idx] for a, t in self.old_stds.items()}}\n                       if hasattr(self, "old_means") else {}),')
 assert new!=old;p.write_text(new)
 (R/'audit'/f'{method}_storage.diff').write_text(''.join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),fromfile=str(src/rel),tofile=str(p))))
shutil.copytree(M/'source_snapshot/frozen_evaluation_protocol',R/'source_snapshot/frozen_evaluation_protocol')
legacy=[]
for method in ['masq','ours']:
 for seed in [1,2,3]:
  src=M/'checkpoints'/f'masq_style_s{seed}_3000' if method=='masq' else PR/'runs/proposed_zero_sum'/f'seed_{seed}'
  cfg=json.loads((src/'resolved_config.json').read_text())
  shutil.copy2(src/'resolved_config.json',R/'configs'/f'{method}_legacy_s{seed}.json')
  for scenario in ['nominal','low_friction','push_disturbance','command_change']:
   ev=M/'eval'/('masq_style' if method=='masq' else 'proposed_reused')/f'seed_{seed}'/scenario
   assert (ev/'scenario_result.json').exists(),ev
   shutil.copytree(ev,R/'eval'/f'{method}_legacy_abs_logratio_v1'/f'seed_{seed}'/scenario)
  legacy.append({'method':method,'seed':seed,'checkpoint':str(src/'model_3000.pt'),'checkpoint_sha256':sha(src/'model_3000.pt'),'config_sha256':sha(src/'resolved_config.json'),'reused':True,'historical_minibatch_log':'unrecorded','historical_initial_state':'unrecorded'})
js(R/'audit/source_reuse.json',audit);js(R/'audit/legacy_runs.json',legacy)
js(R/'STATUS.json',{'stage':'implementation','new_runs':6,'legacy_reused':6,'complete':False})
(R/'EXPERIMENT_PROTOCOL.md').write_text('''# Preregistered controlled protocol
Six reused legacy runs and six fresh analytic-KL runs, MASQ-style four-leg cooperative MARL baseline and proposed_zero_sum Ours, seeds 1–3. Each new run: 4096 environments × 24 steps × 3000 iterations = 294912000 transitions; 5 epochs × 4 minibatches = 60000 scheduler calls. Final selection is cumulative iteration 3000 regardless of behavior. No smoke, short training, tuning, seed selection or extra reward ablations.

Within-method sole intervention: scheduler input legacy_abs_logratio_v1 → analytic_kl_v1, KL(rollout behavior || current pre-update policy). Policy action dimensions summed, batch averaged, four MASQ legs averaged or two Ours roles averaged. Desired KL .01, conditions >.02 decrease /1.5, 0<stat<.005 increase ×1.5, bounds 1e-5..1e-2, initial .001, once after each minibatch actor/critic updates affecting the next update. All actor and critic optimizers remain coupled. No KL penalty/early stop. Timeout gamma V(s_t) approximation retained as a separate limitation.

New scalar diagnostics consume no random draws and do not modify PPO gradients. Old mean/std copied at sampling. Shadow decisions use the same batch and actual lr_before; they are not counterfactual training histories. Signed termination diagnostics are sampled before reset. Initial states are saved; historical initial states are unavailable, so no cross-run bitwise claim.

Evaluation: frozen v2 and command-change-v3, seed1,512 env,1500 measured steps, deterministic final models, four scenarios. Conditional event times retain their original definitions and exclusions. Statistical unit is training seed; mean ± sample SD (ddof1), n3. Comparisons A within MASQ, B within Ours, C legacy methods, D analytic methods. All failed seeds retained. No scientific source/config changes after freeze. Infrastructure failures retained; only own-controller checkpoints may resume to cumulative3000, with physics reset disclosed. Never restart merely for poor behavior.
''')
(R/'LEGACY_REUSE_AUDIT.md').write_text('''All six legacy runs accepted for reuse. Actual successful MASQ repair snapshot and Ours training source manifest validated for every training core file and asset. Configurations, final checkpoint SHA256 and all four existing scenario artifacts retained in audit/legacy_runs.json and configs/. Historical minibatch distributions, decisions and exact floor entry are unrecorded, not grounds for retraining. Ours legacy resolved environment seed field is stale in seeds2/3; actual CLI seed controls make_env before initialization. New configs use the actual training seed. Within-method environment/model/update code comes from its own verified original source. Original outputs remain untouched.
''')
(R/'SINGLE_FACTOR_DIFF.md').write_text('''The only scientific intervention is the statistic passed to the existing _maybe_update_learning_rate method. Dedicated kl_control.install wraps the existing sampling distribution and update evaluation without extra sampling or model construction. Storage generator adds indexed old_means/old_stds while retaining the exact randperm calls and indices. Original losses, optimizer calls/order, GAE and runner learn loop remain intact. Optimizer-step observers measure gradients and parameter deltas without changing them. Save observers attach controller metadata and RNG state. Output paths and experiment/run names are isolated; original save cadence retained. Initial state uses initial_state.pt because Ours legacy model_0.pt denotes the first completed iteration, not initialization. Full source hashes and storage diffs are preserved. MASQ 3D-per-leg and Ours 12D-per-role KL are not equal whole-robot constraints. Routed Ours robot KL is not claimed or obtained by summing role KLs.
''')
print(R)
