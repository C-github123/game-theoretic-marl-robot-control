"""Supplement of the frozen evaluator; original inference order is retained."""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import sys
from types import MethodType

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
from common import verify_protocol, verify_evaluation_source, read_json
sys.path.insert(0, str(ROOT / "unified_retrain_src"))
from unified.config import COEFFICIENTS, METHODS, RUNS, SCENARIOS, SOURCE, overlay
from unified.provenance import sha, source_manifest, write_json


def main():
    protocol = verify_protocol()
    supplement_source = verify_evaluation_source()
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--condition", choices=protocol["conditions"]+["push_x1.0"], required=True)
    parser.add_argument("--phase", choices=("repro","formal"), required=True)
    parser.add_argument("--checkpoint-iteration", type=int, default=3000)
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--command-protocol", choices=("v2", "v3"), default="v3")
    parser.add_argument("--expected-code-hash")
    args = parser.parse_args()
    args.scenario = "push_disturbance" if args.condition.startswith("push_") else args.condition
    if args.phase == "repro":
        assert args.method in ("proposed_zero_sum","masq_baseline") and args.seed == 1 and args.condition in ("nominal","push_x1.0")
    else:
        assert args.condition in protocol["conditions"]
        assert read_json(HERE/"repro_check/summary.json")["status"] == "PASS"
    assert args.num_envs==512 and args.steps==1500 and args.checkpoint_iteration==3000 and args.command_protocol=="v3"
    logical_run = Path(os.path.abspath(args.run_dir))
    run = logical_run.resolve()
    output = HERE/"repro_check"/args.method/("seed_%d"%args.seed)/args.condition if args.phase=="repro" else run/"eval_supplement"/args.condition
    if RUNS not in logical_run.parents or not output.exists() or any(p.name != "eval.log" for p in output.iterdir()):
        raise SystemExit("Use the supplement scheduler with a fresh output directory")
    manifest = source_manifest()
    if args.expected_code_hash != manifest["code_hash"]:
        raise SystemExit("Source changed after evaluation planning")
    saved = json.loads((run / "unified_config.json").read_text())
    complete = json.loads((run / "RUN_COMPLETE.json").read_text())
    checkpoint = run / ("model_%d.pt" % args.checkpoint_iteration)
    checkpoint_hash = sha(checkpoint)
    if complete["checkpoint_sha256"] != checkpoint_hash or complete["iteration"] != args.checkpoint_iteration:
        raise ValueError("Checkpoint does not match completion marker")
    if saved["method"] != args.method or saved["seed"] != args.seed:
        raise ValueError("Run identity mismatch")
    import isaacgym
    import torch
    from legged_gym.envs.go2.go2_config_mappo import GO2RoughCfgMAPPO
    from legged_gym.scripts import eval_mappo_robustness_v2 as v2
    from legged_gym.scripts import eval_metrics_v2 as metrics
    from legged_gym.scripts import command_schedule_v3 as schedule
    from legged_gym.scripts.eval_mappo_command_change_v3 import configure_formal_command_change_env
    from legged_gym.utils.helpers import class_to_dict
    from rsl_rl_marl.utils.normalizer_checkpoint import normalizer_state, restore_normalizers
    from unified.main_controller import TerminationObserver
    from unified.runtime import make_env
    from supplement_metrics import SupplementObserver
    from isaacgym import gymtorch

    cfg = GO2RoughCfgMAPPO()
    overlay(cfg, saved["environment"])
    use_v3 = args.scenario == "command_change" and args.command_protocol == "v3"
    if use_v3:
        configure_formal_command_change_env(cfg)
    else:
        v2.configure_formal_eval_env(cfg, args.scenario)
    cfg.seed = 1
    cfg.env.num_envs = args.num_envs
    ground = {}

    def capture_ground(frame, event, arg):
        if event == "return" and frame.f_code.co_name == "_create_ground_plane":
            p = frame.f_locals["plane_params"]
            ground.update(static_friction=float(p.static_friction), dynamic_friction=float(p.dynamic_friction))
    sys.setprofile(capture_ground)
    try:
        env = make_env(args.method, class_to_dict(cfg), saved["training"], low_friction=args.scenario == "low_friction")
    finally:
        sys.setprofile(None)
    termination = None
    try:
        env.training = False
        state = torch.load(checkpoint, map_location=env.device)
        if state["iter"] != args.checkpoint_iteration or state.get("controller_mode") != "analytic_kl_v1":
            raise ValueError("Unexpected checkpoint iteration or learning-rate controller")
        env.current_learning_iteration = state["iter"]
        q_enabled = args.method in COEFFICIENTS
        initial_norm = normalizer_state(env)
        restore_normalizers(env, state, strict=q_enabled)
        if q_enabled and not all(getattr(env, name).initialized for name in ("prog_rms", "pose_rms")):
            raise ValueError("Training normalizers have not been initialized")
        before_norm = normalizer_state(env)
        for name, norm in before_norm.items():
            for key, value in norm.items():
                checkpoint_value = state[name][key]
                assert torch.equal(value, checkpoint_value.detach().cpu()) if torch.is_tensor(value) else value == checkpoint_value

        def normalizer_json(norms):
            return {name: {key: value.tolist() if torch.is_tensor(value) else value for key, value in fields.items()}
                    for name, fields in norms.items()}
        metadata = dict(group=args.method, training_seed=args.seed, evaluation_seed=1, scenario=args.condition,
                        checkpoint_path=str(checkpoint), checkpoint_sha256=checkpoint_hash)
        episodes = schedule.EpisodeEventTrackerV3(args.num_envs, metadata) if use_v3 else metrics.EpisodeEventTracker(args.num_envs, metadata)
        if use_v3:
            episodes.suppress_initial_resets(env.reset_buf.cpu().tolist())
            sequence_dir = SOURCE / "configs/command_sequences"
            transitions, sequence_manifest = schedule.load_command_sequence(sequence_dir / "evaluation_seed_1.csv",
                                                                            sequence_dir / "evaluation_seed_1_manifest.json")
            current = [transitions[0].old_command.x, transitions[0].old_command.y, transitions[0].old_command.yaw]

            def assign(instance, ids):
                instance.commands[ids.long(), :3] = torch.tensor(current, device=instance.device, dtype=instance.commands.dtype)
            env._resample_commands = MethodType(assign, env)
            env.reset()
            all_ids = torch.arange(env.num_envs, device=env.device)
            assign(env, all_ids)
            by_step = {transition.switch_step: transition for transition in transitions}
            switches = schedule.SwitchEventTracker(args.num_envs, float(env.dt), metadata)
        else:
            episodes.suppress_initial_resets(env.reset_buf.cpu().tolist(), env.time_out_buf.cpu().tolist())
            commands = v2.DeterministicCommandProtocol(env, args.scenario)
            env.reset()
            commands.apply_for_step(0)
        policy_cfg = saved["training"]["policy"]
        if args.method == "masq_baseline":
            from rsl_rl_marl.modules import MASQActorCritic
            model = MASQActorCritic(58, 54, 3, **policy_cfg).to(env.device)
        elif args.method == "single_agent_ppo":
            from rsl_rl.modules import ActorCritic
            model = ActorCritic(54, 54, 12, **policy_cfg).to(env.device)
        else:
            from rsl_rl_marl.modules import MultiAgentActorCritic
            model = MultiAgentActorCritic(54, 54, 12, **policy_cfg).to(env.device)
            v2.install_v2_q_capture(env)
        model.load_state_dict(state["model_state_dict"], strict=True)
        model.eval()
        weights_before = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        get_obs = env.get_observations if args.method == "single_agent_ppo" else env.get_multi_agent_observations
        obs = get_obs()
        physics = dict(ground=ground, randomize_friction=env.cfg.domain_rand.randomize_friction, foot_shapes=[])
        all_friction = []
        for i in range(env.num_envs):
            props = env.gym.get_actor_rigid_shape_properties(env.envs[i], env.actor_handles[i])
            all_friction.extend(float(p.friction) for p in props)
            if i in (0, 1, 2):
                ranges = env.gym.get_actor_rigid_body_shape_indices(env.envs[i], env.actor_handles[i])
                for foot in env.feet_indices.cpu().tolist():
                    for j in range(ranges[foot].start, ranges[foot].start+ranges[foot].count):
                        physics["foot_shapes"].append(dict(env=i, body_index=foot, shape_index=j, friction=float(props[j].friction)))
        physics.update(robot_friction_min=min(all_friction), robot_friction_max=max(all_friction))
        if args.scenario == "low_friction":
            assert all(math.isclose(v, .3, abs_tol=1e-6) for v in [*ground.values(), *all_friction])
            assert not env.cfg.domain_rand.randomize_friction
        write_json(output / "physics.json", physics)
        write_json(output / "resolved_env.json", class_to_dict(env.cfg))
        termination = TerminationObserver(env, output)
        supplement = SupplementObserver(env, output)
        push_samples = []

        def inject_push(step):
            if args.condition == "push_x1.0":
                return v2.inject_formal_push(env, step)
            interval = max(int(round(2.0/float(env.dt))), 1)
            if step == 0 or step % interval:
                return False
            level = protocol["pushes"]["levels"][args.condition]
            direction = -1.0 if (step//interval)%2 else 1.0
            vx, vy = level["vx"]*direction, -level["vy"]*direction
            ids = torch.arange(env.num_envs,device=env.device,dtype=torch.int32)
            env.root_states[:,7], env.root_states[:,8] = vx, vy
            env.gym.set_actor_root_state_tensor_indexed(env.sim,gymtorch.unwrap_tensor(env.root_states),gymtorch.unwrap_tensor(ids),len(ids))
            if step in (100,200,700,1400):
                written = env.root_states[:3,7:9].cpu().tolist()
                env.gym.refresh_actor_root_state_tensor(env.sim)
                refreshed = env.root_states[:3,7:9].cpu().tolist()
                assert all(math.isclose(row[0],vx,abs_tol=1e-6) and math.isclose(row[1],vy,abs_tol=1e-6) for row in written+refreshed)
                push_samples.append(dict(step=step,environment_ids=[0,1,2],requested=[vx,vy],after_write=written,after_simulator_refresh=refreshed))
            return True
        recovery = metrics.RecoveryEventTracker(env.num_envs, float(env.dt), 100, metadata)
        continuous = metrics.MeanMetricAccumulator(("velocity_tracking_error", "foot_slip", "pitch_square", "yaw_tracking_error"))
        q_stats = metrics.MeanMetricAccumulator(metrics.Q_METRIC_NAMES) if q_enabled else None
        rows, pushes, command_rows = [], [], []
        previous = env.commands[:, :3].clone()
        remaining = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        peak = torch.zeros(env.num_envs, device=env.device)
        settling = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        settle_steps = torch.zeros_like(remaining)
        peaks, settle_times = [], []
        switch_count = post_count = 0
        post_tracking = post_slip = 0.
        for step in range(args.steps):
            if use_v3:
                transition = by_step.get(step)
                if transition is not None:
                    before = (env.commands[:, :2]-env.base_lin_vel[:, :2]).norm(dim=1)
                    switches.start_switch(transition, before.cpu().tolist())
                    current[:] = [transition.new_command_x, transition.new_command_y, transition.new_command_yaw]
                    assign(env, all_ids)
                    obs = get_obs()
                    command_rows.append(dict(step=step, command=current[:]))
            elif commands.apply_for_step(step):
                obs = get_obs()
                command_rows.append(dict(step=step, command=env.commands[0, :3].cpu().tolist()))
            if args.scenario == "push_disturbance" and inject_push(step):
                recovery.start_push(step+1)
                supplement.recovery.start(step+1)
                pushes.append(dict(step=step, velocity_xy=env.root_states[0, 7:9].cpu().tolist()))
            with torch.no_grad():
                obs, _, _, done, _ = env.step(model.act_inference(obs))
            timeout = env.time_out_buf.bool()
            fail = done.bool() & ~timeout
            episodes.record_policy_step(step+1, done.cpu().tolist(), timeout.cpu().tolist())
            error = (env.commands[:, :2]-env.base_lin_vel[:, :2]).norm(dim=1)
            gravity = env.projected_gravity[:, 0]
            stance, _, _ = env._phase_masks()
            slip = (env.feet_vel[:, :, :2].norm(dim=2)*stance).sum(1)/stance.sum(1).clamp(min=1)
            values = dict(velocity_tracking_error=float(error.mean()), foot_slip=float(slip.mean()),
                          pitch_square=float(gravity.square().mean()),
                          yaw_tracking_error=float((env.commands[:, 2]-env.base_ang_vel[:, 2]).abs().mean()))
            metrics.ensure_finite_mapping(values, "metrics")
            continuous.update(values)
            rows.append(dict(step=step+1, falls=int(fail.sum()), **values))
            if q_enabled:
                q_stats.update(env.evaluation_v2_q_metrics)
            if args.scenario == "push_disturbance":
                recovery.update(step+1, ((error < .25) & (gravity.abs() < .25)).cpu().tolist(), fail.cpu().tolist())
                supplement.update_recovery(error, fail, timeout)
            if use_v3:
                switches.observe(step+1, error.cpu().tolist(), fail.cpu().tolist(), timeout.cpu().tolist())
            elif args.scenario == "command_change":
                changed = (env.commands[:, :3]-previous).norm(dim=1) > 1e-5
                switch_count += int(changed.sum())
                remaining[changed], peak[changed], settling[changed], settle_steps[changed] = 25, error[changed], True, 0
                active = remaining > 0
                if active.any():
                    post_count += int(active.sum())
                    post_tracking += float(error[active].sum())
                    post_slip += float(slip[active].sum())
                    peak[active] = torch.maximum(peak[active], error[active])
                    remaining[active] -= 1
                    peaks.extend(peak[active & (remaining == 0)].cpu().tolist())
                settle_steps[settling] += 1
                timed_out = settling & (settle_steps >= 50)
                finished = (settling & ((error < .15) | done.bool())) | timed_out
                times = torch.where(timed_out[finished] | done.bool()[finished], torch.full_like(settle_steps[finished], 50), settle_steps[finished])
                settle_times.extend((times.float()*env.dt).cpu().tolist())
                settling[finished] = False
                previous.copy_(env.commands[:, :3])
        means = continuous.means()
        result = dict(metadata, **means, **episodes.finalize(args.steps), **recovery.finalize(args.steps),
                      protocol_version=(schedule.PROTOCOL_VERSION if use_v3 else metrics.PROTOCOL_VERSION)+"+unified-material-normalizer-v1",
                      num_envs=env.num_envs, eval_steps=args.steps, checkpoint_iteration=state["iter"],
                      policy_dt_seconds=float(env.dt), episode_cap_steps=int(env.max_episode_length),
                      initialization_transition_excluded=1, pitch_rms=math.sqrt(means["pitch_square"]),
                      pitch_rms_units="dimensionless projected-gravity proxy", normalizers_frozen=True,
                      normalization_source="checkpoint" if q_enabled else "not used by reward", q_computed=q_enabled,
                      command_protocol=args.command_protocol if args.scenario == "command_change" else "v2",
                      formal_run=env.num_envs == 512 and args.steps == 1500,
                      training_code_hash=complete["code_hash"], evaluation_code_hash=manifest["code_hash"])
        result["first_fall_time_seconds"] = result["first_fall_time_steps"]*float(env.dt)
        if q_enabled:
            result.update(q_stats.means())
            result.update(q_stance_coef=env.cfg.rewards_mappo.q_stance_coef, q_swing_coef=env.cfg.rewards_mappo.q_swing_coef)
        if use_v3:
            result.update(switches.finalize(args.steps))
            if result["formal_run"]:
                schedule.validate_switch_summary(result)
            metrics.atomic_write_csv(output / "per_switch_events.csv", switches.FIELDS, switches.rows)
            write_json(output / "command_sequence_manifest.json", sequence_manifest)
        elif args.scenario == "command_change":
            peaks.extend(peak[remaining > 0].cpu().tolist())
            settle_times.extend([50*env.dt]*int(settling.sum()))
            result.update(command_switch_count=switch_count,
                          post_switch_tracking_error=post_tracking/post_count if post_count else None,
                          switch_window_foot_slip=post_slip/post_count if post_count else None,
                          post_switch_peak_error=sum(peaks)/len(peaks) if peaks else None,
                          settling_time=sum(settle_times)/len(settle_times) if settle_times else None)
        after_norm = normalizer_state(env)
        for name, norm in before_norm.items():
            for key, value in norm.items():
                assert torch.equal(value, after_norm[name][key]) if torch.is_tensor(value) else value == after_norm[name][key]
        assert all(torch.equal(v.detach().cpu(), weights_before[k]) for k, v in model.state_dict().items())
        assert sha(checkpoint) == checkpoint_hash
        write_json(output / "normalizer_restore.json", dict(
            source="checkpoint" if q_enabled else "not used by reward", checkpoint_sha256=checkpoint_hash,
            initial=normalizer_json(initial_norm), restored=normalizer_json(before_norm), after_evaluation=normalizer_json(after_norm),
            restored_matches_checkpoint=True, unchanged_during_evaluation=True, environment_training=env.training))
        metrics.ensure_finite_mapping(result, "scenario_result")
        write_json(output/"legacy_recovery_summary.json",{k:v for k,v in result.items() if k.startswith("recovery_")})
        result.update(supplement.finalize(result, episodes.rows))
        result.update(supplement_protocol="supplement-v1",supplement_protocol_sha256=sha(HERE/"protocol.json"),
                      supplement_source_sha256=sha(HERE/"evaluation_source_freeze.json"),supplement_phase=args.phase,
                      recovery_definition="50 consecutive steps; both roll and pitch proxies; 100-step opportunity")
        write_json(output/"supplement_source_manifest.json",supplement_source)
        write_json(output/"push_samples.json",dict(condition=args.condition,samples=push_samples))
        metrics.ensure_finite_mapping(result, "supplement_result")
        write_json(output / "scenario_result.json", result)
        write_json(output / "termination_diagnostics.json", termination.summary())
        write_json(output / "events.json", dict(pushes=pushes, command_switches=command_rows))
        write_json(output / "source_manifest.json", manifest)
        metrics.atomic_write_csv(output / "per_episode_results.csv", episodes.FIELDS, episodes.rows)
        metrics.atomic_write_csv(output / "recovery_events.csv", recovery.FIELDS, recovery.rows)
        metrics.atomic_write_csv(output / "per_step_metrics.csv", list(rows[0]), rows)
        write_json(output / "validation.json", dict(status="PASS", checkpoint_unchanged=True, model_unchanged=True,
                                                    normalizers_restored_exactly=True, normalizers_unchanged=True,
                                                    low_friction_checked=args.scenario == "low_friction"))
        print(json.dumps(result, indent=2))
    finally:
        if termination is not None:
            termination.close()
        env.gym.destroy_sim(env.sim)


if __name__ == "__main__":
    main()
