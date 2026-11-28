"""paper_v3 E8 trainer = launcher.py plus four allocation variants and one in-memory coefficient override.

paper_v3 trainer: frozen snapshot + registered rewards_mappo overlays (+ default-off C0_pose term).

Reuses _method_v2/launcher.py helpers (source widening, manifest verification). Frozen source untouched.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

CONTROL = Path(__file__).resolve().parent
ROOT = CONTROL.parents[2]
V2 = ROOT / "runs/unified_retrain/_method_v2"
sys.path.insert(0, str(V2))  # for q_observer
spec = importlib.util.spec_from_file_location("v2_launcher", V2 / "launcher.py")
v2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v2)
config, sha = v2.config, v2.sha
STORAGE = Path("/data2/xiuze_xia/jingwen/paper_v3_runs_e8")

V3 = {"sigma_rp": 0.4, "w_pose_angvel": 0.25, "kappa": 0.5}
VARIANTS = {
    "V3_wide_angvel_kappa": ("proposed_zero_sum", dict(V3), 0),
    "C0_pose_1x": ("cooperative", dict(V3), 1),
    "C0_pose_3x": ("cooperative", dict(V3), 3),
    "A_sigma": ("proposed_zero_sum", dict(V3, sigma_rp=0.2), 0),
    "A_angvel": ("proposed_zero_sum", dict(V3, w_pose_angvel=0.0), 0),
    "A_kappa": ("proposed_zero_sum", dict(V3, kappa=0.2), 0),
    "S_sig03": ("proposed_zero_sum", dict(V3, sigma_rp=0.3), 0),
    "S_sig05": ("proposed_zero_sum", dict(V3, sigma_rp=0.5), 0),
    "S_k03": ("proposed_zero_sum", dict(V3, kappa=0.3), 0),
    "S_k07": ("proposed_zero_sum", dict(V3, kappa=0.7), 0),
    "E8_same_sign": ("same_sign", dict(V3), 0),
    "E8_reversed": ("reversed", dict(V3), 0),
    "E8_one_sided": ("one_sided", dict(V3), 0),
    "E8_swing_only": ("cooperative", dict(V3), 0),
}
# E8_swing_only: the frozen `cooperative` entry of COEFFICIENTS is replaced in memory by (stance, swing) = (0, -2).
# The frozen build_config, startup check and per-iteration allocation guard then all use this pair.
COEFFICIENT_OVERRIDE = {"E8_swing_only": (0.0, -2.0)}
EXPECTED_COEFFICIENTS = {"E8_same_sign": (1.0, 1.0), "E8_reversed": (-1.0, 1.0), "E8_one_sided": (2.0, 0.0),
                         "E8_swing_only": (0.0, -2.0)}
SEEDS = tuple(range(1, 9)) + tuple(range(201, 221))


def install_config(variant):
    (cfg_source, _), _ = v2.sources()
    exec(compile(cfg_source, config.__file__, "exec"), config.__dict__)
    original = config.build_config
    method, overlay, _ = VARIANTS[variant]
    if variant in COEFFICIENT_OVERRIDE:
        assert method == "cooperative" and tuple(config.COEFFICIENTS[method]) == (0.0, 0.0)
        config.COEFFICIENTS[method] = COEFFICIENT_OVERRIDE[variant]

    def build_config(m, seed, run, iterations=3000, num_envs=4096):
        assert m == method and seed in SEEDS and iterations == 3000 and num_envs == 4096
        ec, tc = original(m, seed, run, iterations, num_envs)
        assert set(overlay) <= set(ec["rewards_mappo"])
        ec["rewards_mappo"].update(overlay)
        if variant in EXPECTED_COEFFICIENTS:
            pair = (float(ec["rewards_mappo"]["q_stance_coef"]), float(ec["rewards_mappo"]["q_swing_coef"]))
            assert pair == EXPECTED_COEFFICIENTS[variant] == tuple(config.COEFFICIENTS[m]), (variant, pair)
        return ec, tc

    config.build_config = build_config


def install_pose_term(env, multiplier, run):
    """C0_pose: p_t = clamp(m*s(it)*kappa*S_pose_bar, +-m*q_clip), added to BOTH role rewards."""
    import torch
    cfg = env.cfg.rewards_mappo
    assert float(cfg.q_stance_coef) == 0.0 and float(cfg.q_swing_coef) == 0.0
    assert bool(cfg.enable_q_reward) and bool(cfg.normalize_scores)
    q_clip = float(cfg.q_clip)
    assert q_clip > 0
    original = env._assign_agent_rewards
    stats = dict(steps=0, abs_sum=0.0, clip_frac_sum=0.0)

    def wrapped(swing_reward, stance_reward):
        so = torch.exp(-env._reward_orientation() / (cfg.sigma_rp ** 2 + 1e-8))
        sa = torch.exp(-env._reward_ang_vel_xy() / (cfg.sigma_omega ** 2 + 1e-8))
        sh = torch.exp(-env._reward_base_height() / (cfg.sigma_z ** 2 + 1e-8))
        wo = float(getattr(cfg, "w_pose_orientation", 1.0))
        wa = float(getattr(cfg, "w_pose_angvel", 0.0))
        wh = float(getattr(cfg, "w_pose_height", 1.0))
        s_pose = (wo * so + wa * sa + wh * sh) / max(wo + wa + wh, 1e-6)
        bar = env.pose_rms.normalize(s_pose, update=False)
        raw = multiplier * float(env._zero_sum_schedule_scale()) * float(cfg.kappa) * bar
        term = torch.clamp(raw, -multiplier * q_clip, multiplier * q_clip)
        stats["steps"] += 1
        stats["abs_sum"] += float(term.abs().mean())
        stats["clip_frac_sum"] += float((raw.abs() >= multiplier * q_clip - 1e-9).float().mean())
        if stats["steps"] % 2400 == 0:
            with (run / "paper_v3_pose_term.jsonl").open("a") as stream:
                stream.write(json.dumps(dict(steps=stats["steps"], mean_abs=stats["abs_sum"] / stats["steps"],
                                             clip_frac=stats["clip_frac_sum"] / stats["steps"],
                                             iteration=getattr(env, "current_learning_iteration", None))) + "\n")
        return original(swing_reward + term, stance_reward + term)

    env._assign_agent_rewards = wrapped


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    args, remaining = parser.parse_known_args()
    v2.verify()
    install_config(args.variant)
    method, overlay, multiplier = VARIANTS[args.variant]
    observers = []
    import unified.runtime as runtime
    original_env = runtime.make_env

    def make_env(m, ec, tc, *positional, **keywords):
        env = original_env(m, ec, tc, *positional, **keywords)
        run = Path(tc["runner"]["zero_sum_compare_dir"]).parent
        actual = {key: getattr(env.cfg.rewards_mappo, key) for key in ec["rewards_mappo"]}
        assert actual == ec["rewards_mappo"], "Runtime reward config differs from resolved overlay"
        from q_observer import install
        observers.append(install(env, run))
        if multiplier:
            install_pose_term(env, multiplier, run)
        record = dict(variant=args.variant, method=m, seed=ec["seed"], overrides={"rewards_mappo": overlay},
                      cooperative_pose_term_multiplier=multiplier, resolved_rewards_mappo=ec["rewards_mappo"],
                      coefficient_override=COEFFICIENT_OVERRIDE.get(args.variant),
                      expected_coefficients=EXPECTED_COEFFICIENTS.get(args.variant),
                      actual_rewards_mappo=actual, launcher_sha256=sha(Path(__file__)),
                      v2_launcher_sha256=sha(V2 / "launcher.py"), frozen_code_hash=v2.EXPECTED_HASH)
        with (run / "paper_v3_config.json").open("x") as stream:
            json.dump(record, stream, indent=2)
        return env

    runtime.make_env = make_env
    sys.argv = [str(v2.SNAPSHOT / "scripts/unified_train.py")] + remaining
    (_, _), (train_source, _) = v2.sources()
    frozen_path = v2.SNAPSHOT / "scripts/unified_train.py"
    try:
        exec(compile(train_source, str(frozen_path), "exec"), {"__name__": "__main__", "__file__": str(frozen_path)})
    finally:
        for observer in observers:
            observer.close()


if __name__ == "__main__":
    main()
