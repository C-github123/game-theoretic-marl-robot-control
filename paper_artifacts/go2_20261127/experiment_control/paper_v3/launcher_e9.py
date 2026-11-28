"""paper_v3 E9 trainer: frozen single_agent_ppo with two in-memory changes, frozen source untouched.

(1) Reward. The frozen single-policy branch trains on the shared reward R_D only. Here the two role-specific
    terms are added back, so that the policy receives r = R_D + 0.5 * (C_stance + C_swing), i.e. the per-step
    mean of the two role rewards of the cooperative two-policy baseline.
(2) Capacity. Actor and critic hidden layers are widened from (512, 256, 128) to (744, 372, 186), so that the
    actor has 389,682 weights against 387,864 for the two actors of the two-policy methods.

Reuses _method_v2/launcher.py helpers (seed-range widening, source-manifest verification).
"""
import importlib.util
import json
from pathlib import Path
import sys

CONTROL = Path(__file__).resolve().parent
ROOT = CONTROL.parents[2]
V2 = ROOT / "runs/unified_retrain/_method_v2"
spec = importlib.util.spec_from_file_location("v2_launcher", V2 / "launcher.py")
v2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v2)
config, sha = v2.config, v2.sha
STORAGE = Path("/data2/xiuze_xia/jingwen/paper_v3_runs_e9")

VARIANT = "E9_single_matched"
METHOD = "single_agent_ppo"
FROZEN_HIDDEN = [512, 256, 128]
HIDDEN = [744, 372, 186]
SEEDS = tuple(range(201, 221))
# Parameter counts (weights and biases) fixed in the preregistration and re-checked on the built networks.
EXPECTED_PARAMETERS = {"actor": 389682, "critic": 387625, "std": 12}
TWO_POLICY_PARAMETERS = {"actors": 387864, "critics": 385026, "log_std": 24}
TOLERANCE = 1e-5


def install_config():
    (cfg_source, _), _ = v2.sources()
    exec(compile(cfg_source, config.__file__, "exec"), config.__dict__)
    original = config.build_config

    def build_config(m, seed, run, iterations=3000, num_envs=4096):
        assert m == METHOD and seed in SEEDS and iterations == 3000 and num_envs == 4096
        ec, tc = original(m, seed, run, iterations, num_envs)
        assert tc["policy"]["actor_hidden_dims"] == FROZEN_HIDDEN == tc["policy"]["critic_hidden_dims"]
        tc["policy"]["actor_hidden_dims"] = list(HIDDEN)
        tc["policy"]["critic_hidden_dims"] = list(HIDDEN)
        flags = ec["rewards_mappo"]
        assert not flags["enable_q_reward"] and not flags["enable_role_reward"] and not flags["enable_zero_sum_reward"]
        assert (flags["q_stance_coef"], flags["q_swing_coef"]) == (0.0, 0.0) and float(flags["lambda_c"]) == 1.0
        return ec, tc

    config.build_config = build_config


def install_team_reward(env, run):
    """r = R_D + 0.5 * (C_stance + C_swing), verified against the environment's reward buffer at every step."""
    import torch
    cfg = env.cfg.rewards_mappo
    assert type(env).__name__ == "GO2RobotPPO", type(env).__name__
    assert not any(bool(getattr(cfg, k)) for k in ("enable_q_reward", "enable_role_reward", "enable_zero_sum_reward"))
    assert float(cfg.lambda_c) == 1.0 and not bool(env.cfg.rewards.only_positive_rewards)
    original_decompose = env._decompose_scaled_reward_terms
    original_assign = env._assign_agent_rewards
    latest = {}
    sums = torch.zeros(5, device=env.device, dtype=torch.float64)
    worst = torch.zeros(1, device=env.device)
    state = dict(steps=0, window=0)

    def flush(first=False):
        totals = (sums / max(state["window"] * env.num_envs, 1)).cpu().tolist()
        row = dict(steps=state["steps"], iteration=getattr(env, "current_learning_iteration", None),
                   shared_mean=totals[0], stance_role_mean=totals[1], swing_role_mean=totals[2],
                   team_reward_mean=totals[3], role_part_abs_mean=totals[4], max_abs_error=float(worst.item()),
                   tolerance=TOLERANCE)
        failures = []
        if not all(x == x and abs(x) != float("inf") for x in totals + [row["max_abs_error"]]):
            failures.append("Non-finite team reward statistics")
        if row["max_abs_error"] > TOLERANCE:
            failures.append("Reward buffer differs from R_D + 0.5 * (C_stance + C_swing)")
        if row["role_part_abs_mean"] <= 0:
            failures.append("Role-specific part is identically zero; the reward would equal R_D")
        row["status"] = "FAIL" if failures else "PASS"
        if failures:
            row["failures"] = failures
        if first:
            with (run / "e9_reward_startup.json").open("x") as stream:
                json.dump(row, stream, indent=2)
                stream.write("\n")
            print("E9_REWARD_STARTUP", json.dumps(row), flush=True)
        with (run / "e9_team_reward.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        sums.zero_()
        worst.zero_()
        state["window"] = 0
        if failures:
            raise RuntimeError("E9 team reward check failed: " + "; ".join(failures))

    def decompose():
        shared, swing_role, stance_role = original_decompose()
        latest["terms"] = (shared, swing_role, stance_role)
        return shared, swing_role, stance_role

    def assign(swing_reward, stance_reward):
        shared, swing_role, stance_role = latest.pop("terms")
        assert swing_reward is shared and stance_reward is shared  # the frozen single-policy branch passes R_D twice
        original_assign(shared + swing_role, shared + stance_role)  # reward buffer becomes the mean of the two
        role_part = 0.5 * (swing_role + stance_role)
        worst.copy_(torch.maximum(worst, (env.rew_buf - (shared + role_part)).abs().max().reshape(1)))
        sums.add_(torch.stack((shared.sum(), stance_role.sum(), swing_role.sum(), env.rew_buf.sum(),
                               role_part.abs().sum())).double())
        state["steps"] += 1
        state["window"] += 1
        if state["steps"] == 1:
            flush(first=True)
        elif state["steps"] % 2400 == 0:  # every 100 iterations of 24 steps
            flush()

    env._decompose_scaled_reward_terms = decompose
    env._assign_agent_rewards = assign


def main():
    v2.verify()
    install_config()
    import unified.runtime as runtime
    original_env, original_runner = runtime.make_env, runtime.make_runner
    describe = "--describe" in sys.argv

    def make_env(m, ec, tc, *positional, **keywords):
        assert m == METHOD and tc["policy"]["actor_hidden_dims"] == HIDDEN == tc["policy"]["critic_hidden_dims"]
        env = original_env(m, ec, tc, *positional, **keywords)
        run = Path(tc["runner"]["zero_sum_compare_dir"]).parent
        actual = {key: getattr(env.cfg.rewards_mappo, key) for key in ec["rewards_mappo"]}
        assert actual == ec["rewards_mappo"], "Runtime reward config differs from resolved configuration"
        install_team_reward(env, run)
        roles = env.cfg.rewards.mappo_roles
        record = dict(variant=VARIANT, method=m, seed=ec["seed"],
                      reward="R_D + 0.5 * (C_stance + C_swing); per-step mean of the cooperative role rewards",
                      reward_note="allocation_startup.json of the frozen guard still labels the run single_actor_R_D",
                      role_terms={k: list(roles[k] if isinstance(roles, dict) else getattr(roles, k))
                                  for k in ("both", "stance", "swing")},
                      frozen_hidden_dims=FROZEN_HIDDEN, hidden_dims=HIDDEN, expected_parameters=EXPECTED_PARAMETERS,
                      two_policy_parameters=TWO_POLICY_PARAMETERS, resolved_rewards_mappo=ec["rewards_mappo"],
                      launcher_sha256=sha(Path(__file__)), v2_launcher_sha256=sha(V2 / "launcher.py"),
                      frozen_code_hash=v2.EXPECTED_HASH)
        with (run / "e9_config.json").open("x") as stream:
            json.dump(record, stream, indent=2)
            stream.write("\n")
        return env

    def make_runner(m, env, tc, log_dir=None):
        runner = original_runner(m, env, tc, log_dir)
        model = runner.alg.actor_critic
        counts = dict(actor=sum(p.numel() for p in model.actor.parameters()),
                      critic=sum(p.numel() for p in model.critic.parameters()), std=model.std.numel())
        assert counts == EXPECTED_PARAMETERS, counts
        assert type(runner).__name__ == "OnPolicyRunner" and type(runner.alg).__name__ == "PPO"
        with (Path(log_dir) / "e9_parameters.json").open("x") as stream:
            json.dump(dict(single_policy=counts, single_policy_total=sum(counts.values()),
                           two_policy=TWO_POLICY_PARAMETERS, two_policy_total=sum(TWO_POLICY_PARAMETERS.values())),
                      stream, indent=2)
            stream.write("\n")
        print("E9_PARAMETERS", json.dumps(counts), flush=True)
        return runner

    if not describe:
        runtime.make_env = make_env
        runtime.make_runner = make_runner
    sys.argv = [str(v2.SNAPSHOT / "scripts/unified_train.py")] + sys.argv[1:]
    (_, _), (train_source, _) = v2.sources()
    frozen_path = v2.SNAPSHOT / "scripts/unified_train.py"
    exec(compile(train_source, str(frozen_path), "exec"), {"__name__": "__main__", "__file__": str(frozen_path)})


if __name__ == "__main__":
    main()
