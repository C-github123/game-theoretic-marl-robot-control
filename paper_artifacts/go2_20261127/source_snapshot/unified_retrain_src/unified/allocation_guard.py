"""Read-only reward-contract observers for every formal method and seed."""
import json
import math
from pathlib import Path

from unified.config import COEFFICIENTS


def atomic(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def fail(control, run, check, failures):
    if control is not None:
        atomic(Path(control) / "GLOBAL_STOP_REQUEST.json",
               dict(run=str(run), check=check, failures=failures))
    raise RuntimeError(check + ": " + "; ".join(failures))


def inspect_allocation(env, method):
    cfg = env.cfg.rewards_mappo
    actual = [float(cfg.q_stance_coef), float(cfg.q_swing_coef)]
    expected = list(COEFFICIENTS.get(method, (0., 0.)))
    cls = type(env)
    failures = []
    mode = "two_role"
    if method == "masq_baseline":
        mode = "shared_team_R_S"
        expected = None
        if cls.compute_reward.__qualname__ != "GO2RobotMASQ.compute_reward":
            failures.append("MASQ must use its shared-team reward implementation")
        if tuple(env.agent_names) != ("FL", "FR", "RL", "RR"):
            failures.append("MASQ agents differ from the four-leg baseline")
        effective = [0., 0.]
    else:
        effective = actual
        if actual != expected:
            failures.append("Expected %s, got %s" % (expected, actual))
        if method == "single_agent_ppo":
            mode = "single_actor_R_D"
            if any(getattr(cfg, k) for k in ("enable_q_reward", "enable_role_reward", "enable_zero_sum_reward")):
                failures.append("PPO must disable role and q rewards")
            if cls._route_actions.__qualname__ != "GO2RobotPPO._route_actions":
                failures.append("PPO must use direct joint actions")
        elif not all(getattr(cfg, k) for k in ("enable_q_reward", "enable_role_reward", "enable_zero_sum_reward")):
            failures.append("Two-role methods must retain the configured role/q calculation")
    return dict(method=method, status="FAIL" if failures else "PASS", expected_coefficients=expected,
                configured_coefficients=actual, effective_q_coefficients=effective,
                auxiliary_gap_coefficient=effective[0]-effective[1], reward_mode=mode,
                environment_class=cls.__module__ + "." + cls.__name__, failures=failures)


def check_startup(env, method, run, control=None):
    result = inspect_allocation(env, method)
    atomic(run / "allocation_startup.json", result)
    provenance_path = run / "provenance.json"
    if provenance_path.exists():
        provenance = json.loads(provenance_path.read_text())
        provenance["actual_reward_allocation_after_env_creation"] = result
        atomic(provenance_path, provenance)
    print("ALLOCATION_STARTUP", json.dumps(result), flush=True)
    if result["failures"]:
        fail(control, run, "allocation_startup", result["failures"])
    return result


def allocation_errors(q, stance, swing, a, b):
    import torch
    return torch.stack(((stance-a*q).abs().max(), (swing-b*q).abs().max(),
                        ((stance-swing)-(a-b)*q).abs().max()))


def install_allocation_guard(runner, method, run, control=None):
    import torch
    env = runner.env
    a, b = COEFFICIENTS.get(method, (0., 0.))
    checks = run / "checks"
    checks.mkdir(exist_ok=True)
    sums = torch.zeros(4, device=env.device, dtype=torch.float64)
    errors = torch.zeros(4, device=env.device)
    samples = 0

    def capture(q, stance, swing, extra_error=None):
        nonlocal samples
        sums.add_(torch.stack((q.sum(), stance.sum(), swing.sum(), q.abs().sum())).double())
        errors[:3].copy_(torch.maximum(errors[:3], allocation_errors(q, stance, swing, a, b)))
        if extra_error is not None:
            errors[3].copy_(torch.maximum(errors[3], extra_error))
        samples += q.numel()

    if method == "masq_baseline":
        original_reward = env.compute_reward

        def reward():
            original_reward()
            q = env.mappo_step_reward_terms["masq_q_t"]
            capture(q, torch.zeros_like(q), torch.zeros_like(q),
                    torch.maximum(env.agent_reward_gap().abs().max(), q.abs().max()))
        env.compute_reward = reward
        original_audit = runner._audit_reward

        def audit(rewards):
            try:
                return original_audit(rewards)
            except Exception as exc:
                fail(control, run, "shared_team_reward", [repr(exc)])
        runner._audit_reward = audit
    else:
        original_capture = env._set_reward_allocation_step_metrics

        def metrics(raw, q, clip, stance, swing, total):
            original_capture(raw, q, clip, stance, swing, total)
            extra = q.abs().max() if method == "single_agent_ppo" else None
            capture(q, stance, swing, extra)
        env._set_reward_allocation_step_metrics = metrics

    def finish(iteration):
        nonlocal samples
        totals, maxima = sums.cpu().tolist(), errors.cpu().tolist()
        row = dict(iteration=iteration, rollout_iteration=iteration-1, samples=samples,
                   q_mean=totals[0]/max(samples, 1), stance_q_mean=totals[1]/max(samples, 1),
                   swing_q_mean=totals[2]/max(samples, 1), q_abs_mean=totals[3]/max(samples, 1),
                   actual_gap_mean=(totals[1]-totals[2])/max(samples, 1),
                   expected_gap_mean=(a-b)*totals[0]/max(samples, 1), expected_gap_coefficient=a-b,
                   max_stance_error=maxima[0], max_swing_error=maxima[1], max_gap_error=maxima[2],
                   max_baseline_error=maxima[3], status="PASS")
        failures = []
        if not samples or not all(math.isfinite(x) for x in totals + maxima):
            failures.append("Missing or non-finite allocation observations")
        if iteration > 81 and max(maxima) > 1e-7:
            failures.append("Actual reward allocation or role gap differs from method contract")
        if iteration == 82 and method in COEFFICIENTS and totals[3] == 0:
            failures.append("No diagnostic q after warm-up; coefficient check would be vacuous")
        if failures:
            row.update(status="FAIL", failures=failures)
        with (checks / "allocation_iterations.jsonl").open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        if iteration >= 82:
            atomic(checks / "allocation_latest.json", row)
        if iteration == 82:
            atomic(checks / "allocation_82.json", row)
            print("ALLOCATION_WARMUP", json.dumps(row), flush=True)
        sums.zero_()
        errors.zero_()
        samples = 0
        if failures:
            fail(control, run, "allocation_iteration_%d" % iteration, failures)

    def checked_finish(iteration):
        try:
            finish(iteration)
        except Exception as exc:
            fail(control, run, "allocation_guard", [repr(exc)])

    if method == "single_agent_ppo":
        original_log = runner.log

        def log(locs, *args, **kwargs):
            original_log(locs, *args, **kwargs)
            checked_finish(locs["it"]+1)
        runner.log = log
    else:
        original_log = runner._log_iteration

        def log(*args, **kwargs):
            original_log(*args, **kwargs)
            checked_finish(runner.current_learning_iteration)
        runner._log_iteration = log
