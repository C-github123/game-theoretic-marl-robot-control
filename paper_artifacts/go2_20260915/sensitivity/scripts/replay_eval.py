"""MASQ adapter for the existing frozen v2 and command-change-v3 protocols.

The metric/event implementations are loaded from archived, byte-identical
proposed-method sources. No q_t is evaluated for this cooperative baseline.
"""
import argparse
import importlib.util
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
from types import MethodType

import isaacgym  # must precede torch
import torch
from legged_gym.envs import *  # noqa: F403
from legged_gym.utils import get_args, task_registry
from legged_gym.utils.helpers import class_to_dict
from rsl_rl_marl.modules import MultiAgentActorCritic
if os.environ["KL_METHOD"] == "masq":
    from rsl_rl_marl.modules import MASQActorCritic
from controlled_train import frozen_configs, METHOD, MODE
from kl_control import atomic as atomic_json, sha as sha256, TerminationObserver
from datetime import datetime, timezone
def now(): return datetime.now(timezone.utc).isoformat()
REPO=Path(os.environ["KL_ROOT"])/"source_snapshot"/METHOD

PROPOSED = Path('/data/xiuze_xia/jingwen/unitree_rl_gym/github_release/game-theoretic-marl-robot-control')
FROZEN_RUN = PROPOSED / 'runs/reward_allocation_full_20260827_211633'

def archive_protocol(root):
    target = root / 'source_snapshot' / 'frozen_evaluation_protocol'
    target.mkdir(parents=True, exist_ok=True)
    hashes = {}
    modules = {}
    for stem in ('eval_metrics_v2', 'command_schedule_v3', 'eval_mappo_robustness_v2', 'eval_mappo_command_change_v3'):
        source = root / 'source_snapshot' / 'frozen_evaluation_protocol' / (stem + '.py')
        dest = target / source.name
        if not dest.exists():
            temporary = dest.with_suffix('.' + str(os.getpid()) + '.tmp')
            shutil.copy2(source, temporary)
            os.replace(temporary, dest)
        assert sha256(source) == sha256(dest)
        hashes[stem] = sha256(dest)
        name = 'legged_gym.scripts.' + stem
        spec = importlib.util.spec_from_file_location(name, str(dest))
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        modules[stem] = module
    atomic_json(target / 'SHA256.json', hashes)
    return modules, hashes

def evaluate(options):
    root = Path(options.root)
    modules, dependency_hashes = archive_protocol(root)
    metrics = modules['eval_metrics_v2']
    schedule = modules['command_schedule_v3']
    v2 = modules['eval_mappo_robustness_v2']
    v3 = modules['eval_mappo_command_change_v3']
    scenario = options.scenario
    seed = options.training_seed
    assert seed in (1, 2, 3)
    output = root / 'replay_eval' / os.environ['SENS_GROUP'] / f'seed_{seed}' / scenario
    output.mkdir(parents=True, exist_ok=True)
    runtime_sources = json.loads((root/'audit/source_freeze.json').read_text())
    code_hash = sha256(root/'audit/source_freeze.json')
    atomic_json(output/'source_manifest.json', {'code_hash':code_hash,'files':runtime_sources})
    run = Path(os.environ['SENS_RUN'])
    checkpoint = run / 'model_3000.pt'
    verification = json.loads((root / 'audit' / (run.name + '_verification.json')).read_text())
    assert verification['status'] == 'PASS' and verification['checkpoint_sha256'] == sha256(checkpoint)
    sys.argv = [sys.argv[0], '--task', ('go2_masq' if METHOD=='masq' else 'go2_mappo'), '--headless', '--seed', '1',
                '--num_envs', '512', '--sim_device', 'cuda:0', '--rl_device', 'cuda:0']
    args = get_args()
    torch.set_num_threads(4)
    env_cfg, train_cfg = frozen_configs(1)
    params = json.loads((run / 'controlled_resolved_config.json').read_text())
    env_cfg.rewards_mappo.adv_q_scale = params['q_scale']
    env_cfg.rewards_mappo.kappa = params['kappa']
    env_cfg.rewards_mappo.q_clip = params['q_clip']
    if scenario == 'command_change':
        v3.configure_formal_command_change_env(env_cfg)
    else:
        v2.configure_formal_eval_env(env_cfg, scenario)
    atomic_json(output / 'resolved_config.json', class_to_dict(env_cfg))
    ground_application = {}
    def capture_ground(frame, event, arg):
        # Observe the actual PlaneParams passed to gym.add_ground without
        # replacing the simulator call or altering the frozen physical setup.
        if event == 'return' and frame.f_code.co_name == '_create_ground_plane':
            params = frame.f_locals.get('plane_params')
            if params is not None:
                ground_application.update({'static_friction': float(params.static_friction),
                                           'dynamic_friction': float(params.dynamic_friction),
                                           'restitution': float(params.restitution),
                                           'add_ground_return_observed': True})
            sys.setprofile(None)
    sys.setprofile(capture_ground)
    try:
        env, _ = task_registry.make_env(name=('go2_masq' if METHOD=='masq' else 'go2_mappo'), args=args, env_cfg=env_cfg)
    finally:
        sys.setprofile(None)
    assert ground_application.get('add_ground_return_observed')
    assert math.isclose(ground_application['static_friction'], env_cfg.terrain.static_friction, abs_tol=1e-6)
    env.training = False
    assert env.num_envs == 512 and env.max_episode_length == 1502
    assert math.isclose(float(env.dt), 0.02, abs_tol=1e-8)
    metadata = {'group': os.environ['SENS_GROUP'], 'method': METHOD, 'controller_mode': MODE, 'training_seed': seed, 'evaluation_seed': 1,
                'scenario': scenario, 'checkpoint_path': str(checkpoint), 'checkpoint_sha256': sha256(checkpoint)}
    if scenario == 'command_change':
        sequence_root = root / 'configs' / 'command_sequences'
        sequence_meta = json.loads((sequence_root / 'evaluation_seed_1_manifest.json').read_text())
        protocol = dict(command_sequence_path=str(sequence_root / 'evaluation_seed_1.csv'), command_sequence_manifest_path=str(sequence_root / 'evaluation_seed_1_manifest.json'), command_sequence_sha256=sequence_meta['sequence_sha256'])
        sequence_dir = root / 'configs' / 'command_sequences'
        sequence_dir.mkdir(parents=True, exist_ok=True)
        paths = []
        for key in ('command_sequence_path', 'command_sequence_manifest_path'):
            source = Path(protocol[key])
            dest = sequence_dir / source.name
            if not dest.exists():
                temporary = dest.with_suffix('.' + str(os.getpid()) + '.tmp')
                shutil.copy2(source, temporary)
                os.replace(temporary, dest)
            assert sha256(source) == sha256(dest)
            paths.append(dest)
        transitions, sequence_manifest = schedule.load_command_sequence(*paths)
        assert sequence_manifest['sequence_sha256'] == protocol['command_sequence_sha256']
        metadata['command_sequence_sha256'] = sequence_manifest['sequence_sha256']
        current = [transitions[0].old_command.x, transitions[0].old_command.y, transitions[0].old_command.yaw]
        def assign(instance, ids):
            instance.commands[ids.long(), :3] = torch.tensor(current, device=instance.device, dtype=instance.commands.dtype)
        env._resample_commands = MethodType(assign, env)
        episodes = schedule.EpisodeEventTrackerV3(512, metadata)
        episodes.suppress_initial_resets(env.reset_buf.cpu().tolist())
        env.reset()
        all_ids = torch.arange(512, device=env.device)
        assign(env, all_ids)
        switches = schedule.SwitchEventTracker(512, float(env.dt), metadata)
        by_step = {transition.switch_step: transition for transition in transitions}
    else:
        episodes = metrics.EpisodeEventTracker(512, metadata)
        commands = v2.DeterministicCommandProtocol(env, scenario)
        episodes.suppress_initial_resets(env.reset_buf.cpu().tolist(), env.time_out_buf.cpu().tolist())
        env.reset()
        commands.apply_for_step(0)
    recovery = metrics.RecoveryEventTracker(512, float(env.dt), 100, metadata)
    model = (MASQActorCritic(58, 54, 3, **class_to_dict(train_cfg.policy)) if METHOD=='masq' else MultiAgentActorCritic(54,54,12,**class_to_dict(train_cfg.policy))).to(env.device)
    state = torch.load(str(checkpoint), map_location=env.device)
    model.load_state_dict(state['model_state_dict'], strict=True)
    model.eval()
    state_before = {k: v.clone() for k, v in model.state_dict().items()}
    continuous = metrics.MeanMetricAccumulator(('velocity_tracking_error', 'foot_slip', 'pitch_square', 'yaw_tracking_error', 'team_reward'))
    obs = env.get_multi_agent_observations()
    rows, push_rows, command_rows = [], [], []
    shapes = env.gym.get_actor_rigid_shape_properties(env.envs[0], env.actor_handles[0])
    physics = {'scenario': scenario, 'actual_ground_application': ground_application,
               'terrain_static_friction': env.cfg.terrain.static_friction,
               'terrain_dynamic_friction': env.cfg.terrain.dynamic_friction,
               'robot_shape_friction': [float(shape.friction) for shape in shapes],
               'randomize_friction': env.cfg.domain_rand.randomize_friction,
               'automatic_pushes': env.cfg.domain_rand.push_robots}
    termination_observer = TerminationObserver(env, output)
    for zero_step in range(1500):
        step = zero_step + 1
        if scenario == 'command_change':
            transition = by_step.get(zero_step)
            if transition is not None:
                before = (env.commands[:, :2] - env.base_lin_vel[:, :2]).norm(dim=1)
                switches.start_switch(transition, before.cpu().tolist())
                old = env.commands[0, :3].clone()
                current[:] = [transition.new_command_x, transition.new_command_y, transition.new_command_yaw]
                assign(env, all_ids)
                command_rows.append({'zero_based_step': zero_step, 'actual_command': env.commands[0, :3].tolist(),
                                     'actual_delta_xy': float((env.commands[0, :2] - old[:2]).norm()),
                                     'affected_environments': int(((env.commands[:, :2] - old[:2]).norm(dim=1) > 1e-5).sum())})
                # Preserve frozen evaluator's one-policy-step observation refresh
                # latency (the existing getter returns the last observation).
                obs = env.get_multi_agent_observations()
        elif commands.apply_for_step(zero_step):
            obs = env.get_multi_agent_observations()
        if scenario == 'push_disturbance' and v2.inject_formal_push(env, zero_step):
            recovery.start_push(step)
            push_rows.append({'zero_based_step': zero_step, 'root_velocity_xy': env.root_states[0, 7:9].tolist(), 'affected_environments': 512})
        with torch.no_grad():
            actions = model.act_inference(obs)
            obs, _, rewards, dones, _ = env.step(actions)
        done = dones.bool()
        timeout = env.time_out_buf.bool()
        episodes.record_policy_step(step, done.cpu().tolist(), timeout.cpu().tolist())
        error = (env.commands[:, :2] - env.base_lin_vel[:, :2]).norm(dim=1)
        pitch = env.projected_gravity[:, 0]
        if push_rows and push_rows[-1]['zero_based_step'] == zero_step:
            push_rows[-1].update({'post_step_base_velocity_xy': env.base_lin_vel[0, :2].tolist(),
                                 'post_step_tracking_error': float(error[0]),
                                 'post_step_projected_gravity_x': float(pitch[0]),
                                 'post_step_fall_count': int((done & ~timeout).sum())})
        stance, _, _ = env._phase_masks()
        slip = (env.feet_vel[:, :, :2].norm(dim=2) * stance.float()).sum(1) / stance.float().sum(1).clamp(min=1)
        values = {'velocity_tracking_error': float(error.mean()), 'foot_slip': float(slip.mean()),
                  'pitch_square': float(pitch.square().mean()),
                  'yaw_tracking_error': float((env.commands[:, 2] - env.base_ang_vel[:, 2]).abs().mean()),
                  'team_reward': float((rewards['team'] if METHOD=='masq' else .5*(rewards['swing']+rewards['stance'])).mean())}
        metrics.ensure_finite_mapping(values, 'formal metrics')
        if METHOD=='masq': assert all(torch.equal(rewards[a], rewards['team']) for a in model.agent_names)
        for tensor in list(obs.values()) + list(actions.values()):
            assert torch.isfinite(tensor).all()
        continuous.update(values)
        rows.append(dict(values, step=step, fall_count=int((done & ~timeout).sum())))
        if scenario == 'push_disturbance':
            recovery.update(step, ((error < 0.25) & (pitch.abs() < 0.25)).cpu().tolist(), (done & ~timeout).cpu().tolist())
        if scenario == 'command_change':
            switches.observe(step, error.cpu().tolist(), done.cpu().tolist(), timeout.cpu().tolist())
    atomic_json(output/'termination_diagnostics.json',termination_observer.summary())
    means = continuous.means()
    result = dict(metadata, **episodes.finalize(1500), **recovery.finalize(1500), **means)
    result.update({'protocol_version': schedule.PROTOCOL_VERSION if scenario == 'command_change' else metrics.PROTOCOL_VERSION,
                   'checkpoint_iteration': 3000, 'num_envs': 512, 'eval_steps': 1500,
                   'policy_dt_seconds': float(env.dt), 'duration_seconds': 1500 * float(env.dt),
                   'episode_cap_steps': 1502, 'episode_cap_seconds': 30.02,
                   'pitch_rms': math.sqrt(means['pitch_square']), 'initialization_transition_excluded': 1,
                   'agent_reward_gap': 0.0 if METHOD=='masq' else None, 'role_gap': None, 'role_gap_status': 'not included in common controller comparison',
                   'q_computed': METHOD=='ours', 'deterministic_actions': True, 'normalization_state': None,
                   'completed_at': now(), 'physical_gpu': os.environ.get('CUDA_VISIBLE_DEVICES'), 'pid': os.getpid()})
    result['first_fall_time_seconds'] = result['first_fall_time_steps'] * float(env.dt)
    if scenario == 'command_change':
        result.update(switches.finalize(1500))
        schedule.validate_switch_summary(result)
        assert len(command_rows) == 29 and all(row['affected_environments'] == 512 for row in command_rows)
        metrics.atomic_write_csv(output / 'per_switch_events.csv', switches.FIELDS, switches.rows)
        result.update({'switch_interval_steps': 50, 'post_switch_window_steps': 25,
                       'settling_error_threshold': 0.15, 'settling_stable_steps': 1})
    if scenario == 'push_disturbance':
        assert len(push_rows) == 14 and result['recovery_attempt_count'] == 14 * 512
    assert result['initial_reset_suppressed_count'] == 512
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in state_before.items())
    metrics.ensure_finite_mapping(result, 'scenario result')
    metrics.atomic_write_csv(output / 'per_episode_results.csv', episodes.FIELDS, episodes.rows)
    metrics.atomic_write_csv(output / 'recovery_events.csv', recovery.FIELDS, recovery.rows)
    metrics.atomic_write_csv(output / 'per_step_metrics.csv', list(rows[0]), rows)
    atomic_json(output / 'physics_and_events.json', dict(physics, pushes=push_rows, command_switches=command_rows))
    atomic_json(output / 'resolved_protocol.json', {'result': result, 'dependency_hashes': dependency_hashes,
                'runtime_code_hash': code_hash,
                'metric_semantics': 'exact frozen v2/v3 event primitives and sampling order',
                'normalizers_frozen': True, 'model_parameters_unchanged': True,
                'command_observation_latency': 'same one-step getter latency as frozen proposed protocol'})
    atomic_json(output / 'scenario_result.json', result)
    atomic_json(output / 'validation.json', {'status': 'PASS', 'result_sha256': sha256(output / 'scenario_result.json'),
                'checkpoint_sha256': sha256(checkpoint), 'validated_at': now()})
    print(result)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--training-seed', type=int, required=True)
    parser.add_argument('--scenario', choices=('nominal', 'low_friction', 'push_disturbance', 'command_change'), required=True)
    evaluate(parser.parse_args())
