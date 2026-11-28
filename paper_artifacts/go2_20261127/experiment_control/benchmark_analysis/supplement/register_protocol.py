"""Write the prospective supplement registration once, before simulator use."""
import datetime
import hashlib
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
ANALYSIS = HERE.parent
ROOT = ANALYSIS.parents[2]
RUNS = ANALYSIS.parent
METHODS = ["proposed_zero_sum", "cooperative", "same_sign", "reversed", "one_sided", "asymmetric", "masq_baseline", "single_agent_ppo"]
CONDITIONS = ["nominal", "low_friction", "command_change", "push_x1.5", "push_x2.0", "push_x2.5"]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(name, value):
    with (HERE / name).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def main():
    assert not any((HERE / name).exists() for name in ("protocol.json", "protocol.md", "protocol.sha256", "registration.json"))
    sizes = {}
    for scenario in ("nominal", "low_friction", "command_change", "push_disturbance"):
        sizes[scenario] = max(sum(p.stat().st_size for p in (RUNS / m / ("seed_%d" % s) / "eval" / scenario).rglob("*") if p.is_file())
                              for m in METHODS for s in range(1, 9))
    estimate = 64 * (2 * (sizes["nominal"] + sizes["low_friction"] + sizes["command_change"] + 3 * sizes["push_disturbance"]) + 6 * 512 * 1024)
    shared = ["velocity_tracking_error", "pitch_proxy_rms", "roll_proxy_rms", "roll_angle_rms_rad", "pitch_angle_rms_rad",
              "foot_slip", "falls_per_100_episodes", "mean_observed_episode_seconds", "episode_max_abs_roll_mean_rad", "episode_max_abs_pitch_mean_rad",
              "termination_roll_per_100_episodes", "termination_pitch_per_100_episodes", "termination_base_contact_per_100_episodes",
              "termination_other_per_100_episodes", "termination_timeout_per_100_episodes"]
    push_only = ["recovery_success_rate", "recovery_time_success_mean_seconds"]
    refs = ["scripts/unified_eval.py", "unified_retrain_src/legged_gym/scripts/eval_mappo_robustness_v2.py",
            "unified_retrain_src/legged_gym/envs/base/legged_robot.py", "unified_retrain_src/legged_gym/utils/isaacgym_utils.py",
            "unified_retrain_src/legged_gym/scripts/eval_metrics_v2.py", "unified_retrain_src/legged_gym/scripts/command_schedule_v3.py"]
    protocol = dict(version="supplement-v1", registered_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        study_status="Designed after inspecting the primary evaluation; supplementary experiment, not a prospective primary experiment.",
        methods=METHODS, training_seeds=list(range(1, 9)), conditions=CONDITIONS, formal_tasks=384,
        no_training=True, preserve_primary_results=True, no_strength_selection_or_adaptive_reruns=True,
        settings=dict(num_envs=512, policy_steps=1500, evaluation_seed=1, checkpoint="model_3000.pt", checkpoint_iteration=3000,
                      episode_cap_steps=1502, frozen_checkpoint_normalizers=True, baseline_q_diagnostics="NOT_APPLICABLE; no invented normalizer states",
                      randomize_friction=False, random_push=False, observation_noise=False, command_change_protocol="v3",
                      other_protocol="existing v2 with unified material/normalizer handling",
                      low_friction_ground_static=.30, low_friction_ground_dynamic=.30, low_friction_all_robot_shapes=.30),
        pushes=dict(interval_seconds=2., zero_based_steps=list(range(100, 1500, 100)),
                    direction="first (-vx,+vy), then (+vx,-vy), alternating; overwrite planar root velocity, not force",
                    levels={"push_x1.5":dict(multiplier=1.5,vx=1.8,vy=.9), "push_x2.0":dict(multiplier=2.,vx=2.4,vy=1.2),
                            "push_x2.5":dict(multiplier=2.5,vx=3.,vy=1.5)},
                    x1_reference="Reuse all 64 existing eval/push_disturbance results for the intensity-falls plot; do not rerun x1 formally.",
                    amplitude_check="Use the first formal Proposed seed 1 push_x2.5 task; inspect written root-state tensor and simulator-refreshed values at steps 100,200,700,1400 for envs 0,1,2. No amplitude selection."),
        posture=dict(roll_proxy="sqrt(mean(projected_gravity_y**2)); dimensionless",
                     pitch_proxy="sqrt(mean(projected_gravity_x**2)); dimensionless; retains the main definition",
                     quaternion_order="xyzw, body-to-world rotation",
                     euler_order="extrinsic XYZ (roll,pitch,yaw), equivalently intrinsic ZYX; R=Rz(yaw) Ry(pitch) Rx(roll)",
                     angles="signed roll [-pi,pi], pitch [-pi/2,pi/2], radians; reuse legged_gym.utils.isaacgym_utils.get_euler_xyz, already evaluated as env.rpy from base_quat",
                     sampling="Read env.rpy and projected_gravity after physics and original check_termination, before reset_idx; never substitute reset orientation. Record all 512 environments at all 1500 measured steps.",
                     episode_maxima="Maximum absolute true roll/pitch over each observed episode including its terminal sample; include right-censored episodes, identified explicitly; aggregate episode maxima within each run."),
        termination=dict(source="unified_retrain_src/legged_gym/envs/base/legged_robot.py:118-124",
                         quaternion_helper="unified_retrain_src/legged_gym/utils/isaacgym_utils.py:11-30",
                         roll_threshold_rad=.8,pitch_threshold_rad=1.,contact_force_norm_threshold=1.,
                         contact_bodies="Actual cfg.asset.terminate_after_contacts_on is ['base']; save resolved names/indices and assert this mapping",
                         timeout="episode_length_buf > max_episode_length (1502), strict >; timeouts are not falls even if another flag co-occurs",
                         exclusive_priority=["timeout","base_contact","roll","pitch","other"],
                         overlap="Save every roll/pitch/contact flag and roll-only flag for each fall; report multi-label percentages as overlapping, not summing to 100%",
                         roll_question="Report both any-roll and roll-only shares among observed falls per seed and pooled diagnostic counts. More than 50% is descriptive majority; zero-fall seeds have undefined cause shares. Co-occurrence does not establish a unique causal mechanism."),
        recovery=dict(primary_definition="50 consecutive measured policy steps with tracking error <0.25 m/s and absolute roll and pitch projected-gravity proxies both <0.25",
                      time_origin="Push applied immediately before measured step 101,201,...; elapsed=(completion_step-push_first_measured_step+1)*dt, includes all 50 confirmation steps",
                      opportunity_steps=100, priority=["non-timeout fall=failure","episode timeout=censored","50-step streak=success","100 steps without success=failure"],
                      boundaries="Unresolved event interrupted by a new push is censored; horizon or episode time-limit truncation is censored. A fully observed 100-step window without recovery is failure.",
                      rate="success/(success+failure); separately report failure and censored counts",
                      mean_time="Successful events only. If none, null/NOT_DEFINED, never zero. Do not compare this new success definition to legacy x1 success rates."),
        endpoints=dict(primary=[dict(condition=c,metric=m) for c in CONDITIONS[3:] for m in ("falls_per_100_episodes","recovery_success_rate")],
                       shared_metrics=shared,push_only_metrics=push_only,
                       auxiliary="Raw event counts, overlap shares, q diagnostics, and old evaluator fields are audit/descriptive fields, not additional unregistered hypothesis tests."),
        statistics=dict(unit="training seed",n=8, within_run="Mean over env-step exposures for continuous metrics; RMS before between-seed aggregation; rates from run event counts; episode maxima averaged over run episodes",
                        descriptive="Mean, sample SD (ddof=1), Student-t 95% CI (df=7); do not clip intervals",
                        contrasts="Proposed minus each of seven alternatives; same prespecified endpoints at all six conditions",
                        ci="Unadjusted Welch t 95% CI", permutation="All C(16,8)=12870 independent-label allocations; two-sided absolute mean difference; ties included, no pseudocount; tolerance 1e-12 * max(1,abs(values))",
                        effect="Hedges g with pooled sample SD and exact Gamma small-sample correction df=14; undefined for zero pooled SD",
                        holm_primary_planned=42, holm_global_planned=672,
                        family_formula="Primary: 2 endpoints * 3 pushes * 7 comparators =42. Global: 15 shared endpoints * 6 conditions * 7 + 2 push-only endpoints * 3 * 7 =672, including primary.",
                        missing="Retain every seed. A comparison requires all eight finite values per method; otherwise report NOT_TESTABLE. Reserve its place in both fixed Holm families with an internal p=1 (not a reported measured p). For conditional recovery time describe available values with n_available and show missing seeds; never impute or drop a run from other endpoints.",
                        zero_variance="Degenerate t interval is descriptive, not evidence of zero population risk; g undefined. All-zero/all-high-fall levels are retained."),
        reproduction=dict(tasks=[dict(method=m,seed=1,condition=c) for m in ("proposed_zero_sum","masq_baseline") for c in ("nominal","push_x1.0")],
                          baseline="Existing eval/nominal or eval/push_disturbance; prefer the original task GPU among authorized GPUs",
                          metrics=["velocity_tracking_error","pitch_rms","foot_slip","falls_per_100_episodes"],
                          tolerance=dict(continuous_absolute=1e-12,continuous_relative=1e-10,event_counts="exact"),
                          action="Any mismatch stops all formal evaluations; report each difference and investigation, no tolerance adjustment or selective retries",
                          output="supplement/repro_check; excluded from formal statistics"),
        resources=dict(gpus=[2,3,5],conditional_gpu=6, own_concurrency_per_gpu=1,
                       gpu6_rule="free memory strictly greater than measured task peak + 2048 MiB before each launch",
                       initial_memory_reference="Previous complete-task peak 2782 MiB; update using supplement reproduction task measurements",
                       max_output_bytes=3000000000,min_data_free_bytes=5000000000,
                       disk_estimate_bytes=estimate, disk_estimate_formula="64 * (2*(largest existing nominal + low_friction + command_change + 3*push) + 6*0.5 MiB). Compact new event records are gzip-compressed. Re-estimate from reproduction and first formal x2.5 result and enforce runtime size/free-space guard.",
                       historical_max_bytes=sizes),
        output=dict(formal="runs/unified_retrain/{method}/seed_{n}/eval_supplement/{condition}/",analysis=str(HERE),
                    existing_directories="Refuse nonempty or existing result directories; no overwrite or deletion"),
        source_sha256={name:sha(ROOT/name) for name in refs},
        amendments="Never modify protocol.json, protocol.md or protocol.sha256. Any necessary protocol change requires protocol_v2.* with explicit reasons; preserve v1.",
        limitation="This supplemental experiment was designed after seeing the primary evaluation results. Push levels were fixed before any supplemental evaluation and will not be adjusted based on outcomes.")
    assert estimate<3000000000, ("Estimated outputs exceed 3 GB",estimate)
    assert shutil.disk_usage("/data").free>=5000000000
    write_json("protocol.json",protocol)
    md="# Supplementary Evaluation Protocol v1\n\nRegistered: "+protocol["registered_at"]+"\n\n"
    md+="This is a supplementary experiment designed after inspecting the main results. All levels and analysis choices below are fixed before any supplementary simulator execution. No pilot is used to select a push level. No training, deletions, primary-result overwrites, or training-source edits are authorized.\n\n"
    md+="The JSON below is the complete human-readable registration, including settings, all endpoint names, termination thresholds, Euler convention, recovery censoring, reproduction tolerances, fixed Holm families, disk gates, and code references. protocol.json is the structured equivalent. protocol.sha256 hashes both files; registration.json additionally seals all three files.\n\n```json\n"+json.dumps(protocol,indent=2,ensure_ascii=False)+"\n```\n"
    with (HERE/"protocol.md").open("x") as stream:
        stream.write(md)
    hashes={name:sha(HERE/name) for name in ("protocol.json","protocol.md")}
    with (HERE/"protocol.sha256").open("x") as stream:
        stream.write("".join(value+"  "+name+"\n" for name,value in hashes.items()))
    hashes["protocol.sha256"]=sha(HERE/"protocol.sha256")
    write_json("registration.json",dict(sealed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),hashes=hashes,simulator_not_run=True))
    write_json("disk_estimate.json",dict(estimated_bytes=estimate,estimated_GB=estimate/1e9,passes=True,
        free_bytes={p:shutil.disk_usage(p).free for p in ("/data","/data1")},historical_max_bytes=sizes))
    print(json.dumps(dict(protocol_hashes=hashes,estimated_GB=estimate/1e9,primary_tests=42,global_tests=672),indent=2))


if __name__ == "__main__":
    main()
