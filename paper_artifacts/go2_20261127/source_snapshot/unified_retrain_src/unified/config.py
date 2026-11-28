"""Pure configuration construction, also usable by CPU-only dry runs."""
import copy
import json
import os
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("UNIFIED_WORKSPACE_ROOT", str(SOURCE.parent))).resolve()
RUNS = ROOT / "runs/unified_retrain"
METHODS = ("proposed_zero_sum", "cooperative", "same_sign", "reversed", "one_sided",
           "asymmetric", "masq_baseline", "single_agent_ppo")
SCENARIOS = ("nominal", "low_friction", "push_disturbance", "command_change")
COEFFICIENTS = {
    "proposed_zero_sum": (1., -1.), "cooperative": (0., 0.), "same_sign": (1., 1.),
    "reversed": (-1., 1.),
    "one_sided": (2., 0.),  # Match the old ablation and Proposed's 2q role gap.
    "asymmetric": (4./3., -2./3.),
}


def build_config(method, seed, run, iterations=3000, num_envs=4096):
    if method not in METHODS or seed not in range(1, 9):
        raise ValueError("Unknown method or seed outside 1..8")
    template = "masq" if method == "masq_baseline" else "ours"
    saved = json.loads((SOURCE / "configs" / (template + ".json")).read_text())
    ec = copy.deepcopy(saved["environment" if template == "masq" else "environment_config"])
    tc = copy.deepcopy(saved["training" if template == "masq" else "training_config"])
    ec["seed"] = tc["seed"] = seed
    ec["env"]["num_envs"] = num_envs
    ec["env"]["test"] = False
    ec["asset"]["file"] = str(SOURCE / "resources/robots/go2/urdf/go2.urdf")
    tc["algorithm"]["controller_mode"] = "analytic_kl_v1"
    tc["runner"].update(max_iterations=iterations, save_interval=500, resume=False, resume_path=None,
                         experiment_name="unified_retrain", run_name="%s_seed_%d" % (method, seed),
                         zero_sum_compare_dir=str(Path(run) / "comparison"))
    if method in COEFFICIENTS:
        a, b = COEFFICIENTS[method]
        ec["rewards_mappo"].update(q_stance_coef=a, q_swing_coef=b, reward_allocation_group=method,
                                    enable_q_reward=True, enable_role_reward=True, enable_zero_sum_reward=True,
                                    one_sided_zero_sum=False, lambda_c=1.)
    elif method == "single_agent_ppo":
        ec["rewards_mappo"].update(enable_q_reward=False, enable_role_reward=False, enable_zero_sum_reward=False,
                                    q_stance_coef=0., q_swing_coef=0.)
        tc["algorithm"].pop("critic_target", None)
        tc["runner"].update(policy_class_name="ActorCritic", algorithm_class_name="PPO")
        tc["runner_class_name"] = "OnPolicyRunner"
    return ec, tc


def overlay(target, values):
    for key, value in values.items():
        if key == "init_member_classes":
            continue
        if isinstance(target, dict):
            target[key] = copy.deepcopy(value)
        elif isinstance(value, dict) and hasattr(target, key):
            overlay(getattr(target, key), value)
        else:
            setattr(target, key, copy.deepcopy(value))


def preserve_reward_coefficients(args, q_cfg):
    """Pass non-default method coefficients through the legacy CLI resolver."""
    explicit = any(getattr(args, name, None) is not None for name in ("q_stance_coef", "q_swing_coef"))
    legacy = any(getattr(args, name, False) for name in
                 ("disable_q_reward", "disable_zero_sum_reward", "one_sided_zero_sum"))
    pair = (float(q_cfg.q_stance_coef), float(q_cfg.q_swing_coef))
    # Proposed retains the original resolver path, without mutating its args.
    if not explicit and not legacy and pair != (1., -1.):
        args.q_stance_coef, args.q_swing_coef = pair
