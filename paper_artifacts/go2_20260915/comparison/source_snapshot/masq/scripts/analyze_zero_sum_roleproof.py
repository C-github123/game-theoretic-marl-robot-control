#!/usr/bin/env python3
import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

try:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
except Exception as exc:
    raise SystemExit('TensorBoard is required: pip install tensorboard') from exc


RUN_ORDER = [
    'baseline',
    'early_q003',
    'delay_q0015',
    'delay_q002',
    'delay_q003',
]

DEFAULT_PROJECT_ROOT = Path(__file__).resolve().parents[1]

RUN_KEYWORDS = {
    'baseline': 'baseline_roleproof_v5_3000',
    'early_q003': 'zero_sum_early_q003_roleproof_v5_3000',
    'delay_q0015': 'zero_sum_delay_q0015_roleproof_v5_3000',
    'delay_q002': 'zero_sum_delay_q002_roleproof_v5_3000',
    'delay_q003': 'zero_sum_delay_q003_roleproof_v5_3000',
}

TAG_CANDIDATES = {
    'joint_reward': [
        'MAPPO/Train/mean_joint_episode_reward',
        'MAPPO/Train/mean_joint_reward',
        'Train/mean_reward',
    ],
    'episode_length': ['Train/mean_episode_length'],
    'done_rate': ['MAPPO/Train/mean_done_rate', 'Train/mean_done_rate'],
    'swing_agent': [
        'MAPPO/Swing/rew_swing_agent',
        'Episode/rew_swing_agent',
        'MAPPO/Train/mean_swing_episode_reward',
        'MAPPO/Train/mean_swing_reward',
    ],
    'stance_agent': [
        'MAPPO/Stance/rew_stance_agent',
        'Episode/rew_stance_agent',
        'MAPPO/Train/mean_stance_episode_reward',
        'MAPPO/Train/mean_stance_reward',
    ],
    'role_gap': ['MAPPO/Global/rew_role_gap', 'Episode/rew_role_gap'],
    'q_abs': ['MAPPO/Global/rew_q_abs', 'Episode/rew_q_abs'],
    'q_t': ['MAPPO/Global/rew_q_t', 'Episode/rew_q_t'],
    'q_clip_frac': ['MAPPO/Global/rew_q_clip_frac', 'Episode/rew_q_clip_frac'],
    'shared': ['MAPPO/Global/rew_shared', 'Episode/rew_shared'],
    'pitch': ['MAPPO/Global/rew_pitch', 'Episode/rew_pitch'],
    'orientation': ['MAPPO/Global/rew_orientation', 'Episode/rew_orientation'],
    's_prog': ['MAPPO/Global/rew_s_prog', 'Episode/rew_s_prog'],
    's_pose': ['MAPPO/Global/rew_s_pose', 'Episode/rew_s_pose'],
    'swing_clearance': ['MAPPO/Swing/rew_swing_clearance', 'Episode/rew_swing_clearance'],
    'tracking_lin_vel': ['MAPPO/Stance/rew_tracking_lin_vel', 'Episode/rew_tracking_lin_vel'],
}


def find_event_dirs(log_root: Path):
    run_dirs = {}
    if not log_root.exists():
        raise FileNotFoundError(f'log root does not exist: {log_root}')
    for path in log_root.rglob('*'):
        if not path.is_dir():
            continue
        if not list(path.glob('events.out.tfevents.*')):
            continue
        name = path.name
        for label, keyword in RUN_KEYWORDS.items():
            if keyword in name:
                run_dirs[label] = path
    return run_dirs


def load_one_run(run_dir: Path):
    acc = EventAccumulator(str(run_dir), size_guidance={'scalars': 0})
    acc.Reload()
    tags = set(acc.Tags().get('scalars', []))
    data = {}
    selected_tags = {}
    for metric, candidates in TAG_CANDIDATES.items():
        chosen = None
        for tag in candidates:
            if tag in tags:
                chosen = tag
                break
        if chosen is None:
            continue
        events = acc.Scalars(chosen)
        series = [(int(e.step), float(e.value)) for e in events if math.isfinite(float(e.value))]
        if series:
            data[metric] = sorted(series, key=lambda x: x[0])
            selected_tags[metric] = chosen
    return data, selected_tags, sorted(tags)


def final_mean(series, window=300):
    if not series:
        return float('nan')
    vals = [v for _, v in series[-window:] if math.isfinite(v)]
    return sum(vals) / len(vals) if vals else float('nan')


def final_std(series, window=300):
    vals = [v for _, v in series[-window:] if math.isfinite(v)]
    if not vals:
        return float('nan')
    mu = sum(vals) / len(vals)
    return math.sqrt(sum((x - mu) ** 2 for x in vals) / len(vals))


def t90(series, final_window=300):
    target = final_mean(series, final_window)
    if not math.isfinite(target):
        return float('nan')
    threshold = 0.9 * target
    for it, val in series:
        if math.isfinite(val) and val >= threshold:
            return float(it)
    return float('nan')


def stable_iter(series, final_window=300, tol_ratio=0.10, min_iters=200):
    if not series:
        return float('nan')
    target = final_mean(series, final_window)
    if not math.isfinite(target):
        return float('nan')
    tol = max(abs(target) * tol_ratio, 1e-6)
    n = len(series)
    for i in range(n):
        start_it = series[i][0]
        ok_until = start_it + min_iters
        seen_end = False
        ok = True
        for it, val in series[i:]:
            if it <= ok_until:
                if abs(val - target) > tol:
                    ok = False
                    break
                seen_end = True
            else:
                break
        if ok and seen_end:
            return float(start_it)
    return float('nan')


def safe_ratio(a, b):
    if math.isfinite(a) and math.isfinite(b) and abs(b) > 1e-12:
        return a / b
    return float('nan')


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, '') for k in fields})


def format_value(x):
    if isinstance(x, float):
        if not math.isfinite(x):
            return ''
        return f'{x:.6g}'
    return str(x)


def write_markdown(path, rows, fields):
    lines = []
    lines.append('# Zero-sum role-proof summary')
    lines.append('')
    lines.append('| ' + ' | '.join(fields) + ' |')
    lines.append('| ' + ' | '.join(['---'] * len(fields)) + ' |')
    for row in rows:
        lines.append('| ' + ' | '.join(format_value(row.get(f, '')) for f in fields) + ' |')
    lines.append('')
    lines.append('Recommended evidence rule: delayed zero-sum is useful when joint reward stays close to baseline, Role-T90 is lower, role_gap stabilizes earlier, q_ratio stays in a moderate range, and pitch/orientation do not degrade.')
    path.write_text('\n'.join(lines) + '\n')


def plot_metric(all_data, metric, out_path, title=None, ylabel=None):
    plt.figure(figsize=(12, 7))
    found = False
    for label in RUN_ORDER:
        data = all_data.get(label, {})
        if metric not in data:
            continue
        series = data[metric]
        if not series:
            continue
        xs = [x for x, _ in series]
        ys = [y for _, y in series]
        plt.plot(xs, ys, linewidth=1.8, label=label)
        found = True
    if not found:
        plt.close()
        return False
    plt.title(title or metric)
    plt.xlabel('Iteration')
    plt.ylabel(ylabel or metric)
    plt.grid(True, alpha=0.3)
    plt.legend(frameon=False, fontsize=9)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=180)
    plt.close()
    return True


def plot_dual(all_data, metric_a, metric_b, out_path, title):
    plt.figure(figsize=(12, 7))
    found = False
    for label in RUN_ORDER:
        data = all_data.get(label, {})
        for metric, linestyle in [(metric_a, '-'), (metric_b, '--')]:
            if metric not in data:
                continue
            series = data[metric]
            xs = [x for x, _ in series]
            ys = [y for _, y in series]
            plt.plot(xs, ys, linewidth=1.8, linestyle=linestyle, label=f'{label}:{metric}')
            found = True
    if not found:
        plt.close()
        return False
    plt.title(title)
    plt.xlabel('Iteration')
    plt.grid(True, alpha=0.3)
    plt.legend(frameon=False, fontsize=8, ncol=2)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=180)
    plt.close()
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project-root', default=str(DEFAULT_PROJECT_ROOT))
    parser.add_argument('--experiment-name', default='rough_go2_mappo_roleproof_v5')
    parser.add_argument('--compare-dir', default=None)
    parser.add_argument('--final-window', type=int, default=300)
    args = parser.parse_args()

    project_root = Path(args.project_root)
    log_root = project_root / 'logs' / args.experiment_name
    compare_dir = Path(args.compare_dir) if args.compare_dir else project_root / 'experiments' / 'zero_sum_roleproof_v5_compare'
    plot_dir = compare_dir / 'roleproof_plots'
    plot_dir.mkdir(parents=True, exist_ok=True)

    run_dirs = find_event_dirs(log_root)
    all_data = {}
    all_tags = {}
    selected_tags = {}
    for label in RUN_ORDER:
        if label not in run_dirs:
            continue
        data, selected, tags = load_one_run(run_dirs[label])
        all_data[label] = data
        all_tags[label] = tags
        selected_tags[label] = selected

    rows = []
    baseline_joint = final_mean(all_data.get('baseline', {}).get('joint_reward', []), args.final_window)
    baseline_role_t90 = float('nan')
    for label in RUN_ORDER:
        data = all_data.get(label)
        if not data:
            continue
        joint = data.get('joint_reward', [])
        swing = data.get('swing_agent', [])
        stance = data.get('stance_agent', [])
        role_gap = data.get('role_gap', [])
        q_abs = data.get('q_abs', [])
        shared = data.get('shared', [])

        t90_swing = t90(swing, args.final_window)
        t90_stance = t90(stance, args.final_window)
        role_t90 = max(t90_swing, t90_stance) if math.isfinite(t90_swing) and math.isfinite(t90_stance) else float('nan')
        if label == 'baseline':
            baseline_role_t90 = role_t90
        row = {
            'run': label,
            'joint_T90': t90(joint, args.final_window),
            'final_joint_reward': final_mean(joint, args.final_window),
            'joint_ratio_vs_baseline': safe_ratio(final_mean(joint, args.final_window), baseline_joint),
            'T90_swing': t90_swing,
            'T90_stance': t90_stance,
            'Role_T90': role_t90,
            'Role_T90_delta_vs_baseline': role_t90 - baseline_role_t90 if math.isfinite(role_t90) and math.isfinite(baseline_role_t90) else float('nan'),
            'role_gap_stable_iter': stable_iter(role_gap, args.final_window),
            'role_gap_mean': final_mean(role_gap, args.final_window),
            'role_gap_std': final_std(role_gap, args.final_window),
            'q_abs_mean': final_mean(q_abs, args.final_window),
            'q_ratio': safe_ratio(final_mean(q_abs, args.final_window), final_mean(shared, args.final_window)),
            'q_clip_frac_mean': final_mean(data.get('q_clip_frac', []), args.final_window),
            'pitch_mean': final_mean(data.get('pitch', []), args.final_window),
            'orientation_mean': final_mean(data.get('orientation', []), args.final_window),
            'tracking_lin_vel_mean': final_mean(data.get('tracking_lin_vel', []), args.final_window),
            'swing_clearance_mean': final_mean(data.get('swing_clearance', []), args.final_window),
            'log_dir': str(run_dirs[label]),
        }
        rows.append(row)

    fields = [
        'run', 'joint_T90', 'final_joint_reward', 'joint_ratio_vs_baseline',
        'T90_swing', 'T90_stance', 'Role_T90', 'Role_T90_delta_vs_baseline',
        'role_gap_stable_iter', 'role_gap_mean', 'role_gap_std',
        'q_abs_mean', 'q_ratio', 'q_clip_frac_mean',
        'pitch_mean', 'orientation_mean', 'tracking_lin_vel_mean', 'swing_clearance_mean', 'log_dir'
    ]
    write_csv(compare_dir / 'roleproof_summary.csv', rows, fields)
    write_markdown(compare_dir / 'roleproof_summary.md', rows, fields)

    plot_metric(all_data, 'joint_reward', plot_dir / 'joint_reward.png', 'Joint reward')
    plot_dual(all_data, 'swing_agent', 'stance_agent', plot_dir / 'role_agent_rewards.png', 'Swing and stance agent rewards')
    plot_metric(all_data, 'role_gap', plot_dir / 'role_gap.png', 'Role gap')
    plot_dual(all_data, 'q_abs', 'q_clip_frac', plot_dir / 'zero_sum_strength.png', 'Zero-sum strength')
    plot_dual(all_data, 'pitch', 'orientation', plot_dir / 'posture_terms.png', 'Pitch and orientation')
    plot_dual(all_data, 'tracking_lin_vel', 'swing_clearance', plot_dir / 'locomotion_quality.png', 'Tracking and swing clearance')

    tag_report = compare_dir / 'available_tags.txt'
    with open(tag_report, 'w') as f:
        for label in RUN_ORDER:
            if label not in selected_tags:
                f.write(f'===== {label}: missing =====\n')
                continue
            f.write(f'===== {label}: selected tags =====\n')
            for k, v in sorted(selected_tags[label].items()):
                f.write(f'{k}: {v}\n')
            f.write('\n')

    print(f'wrote {compare_dir / "roleproof_summary.csv"}')
    print(f'wrote {compare_dir / "roleproof_summary.md"}')
    print(f'wrote plots to {plot_dir}')


if __name__ == '__main__':
    main()
