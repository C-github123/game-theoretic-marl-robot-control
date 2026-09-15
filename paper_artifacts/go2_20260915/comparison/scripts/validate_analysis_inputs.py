from pathlib import Path
import json,csv,statistics
R=Path('/data1/tmp/masq_ours_kl_controlled_20260907_212446');rows=[]
for p in sorted(R.glob('eval/*legacy*/seed_*/*/scenario_result.json')):
 r=json.loads(p.read_text());eps=list(csv.DictReader(open(p.parent/'per_episode_results.csv')));falls=[e for e in eps if e['outcome']=='fall'];assert len(falls)==r['fall_event_count'];assert sum(int(e['episode_length_steps']) for e in eps)==768000
 assert abs(statistics.mean(int(e['episode_length_steps']) for e in eps)-r['mean_episode_length'])<1e-9
 row={'result':str(p),'falls':len(falls),'fallen_environments':len(set(e['environment_id'] for e in falls)),'segments':len(eps),'total_observed_env_steps':768000}
 if r['scenario']=='command_change':
  sw=list(csv.DictReader(open(p.parent/'per_switch_events.csv')));assert len(sw)==14848;ns=[int(e['post_window_sample_count']) for e in sw];assert min(ns)>=1 and max(ns)<=25;row['actual_window_samples_min']=min(ns);row['actual_window_samples_mean']=statistics.mean(ns)
 rows.append(row)
assert len(rows)==24
(R/'audit/legacy_event_reconstruction.json').write_text(json.dumps({'status':'PASS','rows':rows},indent=2)+'\n');print('Legacy 24 episode/event reconstructions PASS')
