"""E6 extra robustness conditions on stage-2 checkpoints, using the stage-2 evaluator (frozen confirm_lowfric_v1
unified_eval) with one registered perturbation each:
  payload_1kg / payload_2kg : base mass +1 / +2 kg for every env (randomize_base_mass with range [m, m]); nominal otherwise
  motor_0.8                 : all joint torques scaled x0.8 after the frozen PD law and clipping; nominal otherwise
  slippery                  : registered fallback (no patch terrain): ground mu 0.15, each env's robot shapes drawn
                              uniformly in [0.15, 0.30] (fixed numpy seed 20261126); low-friction scenario otherwise
Outputs: paper_v3_runs/E6_robustness/<variant>/seed_<s>/<condition>/ ; stage-2 folders untouched.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys

V2 = Path("/data/xiuze_xia/jingwen/unitree_rl_gym/runs/unified_retrain/_method_v2")
spec = importlib.util.spec_from_file_location("method_v2_evaluate", V2 / "evaluate.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)
OUT_ROOT = Path("/data/xiuze_xia/jingwen/paper_v3_runs/E6_robustness")
CONDITIONS = ("payload_1kg", "payload_2kg", "motor_0.8", "slippery")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", required=True)
    parser.add_argument("--method", choices=("proposed_zero_sum", "cooperative"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--condition", choices=CONDITIONS, required=True)
    args = parser.parse_args()
    run = (ev.STORAGE / args.variant / ("seed_%d" % args.seed)).resolve()
    assert (run / "RUN_COMPLETE.json").exists()
    output = OUT_ROOT / args.variant / ("seed_%d" % args.seed) / args.condition
    assert output.is_dir() and not any(output.iterdir()), output
    (output / "eval.log").touch()
    manifest = ev.verify_source()
    os.environ["UNIFIED_WORKSPACE_ROOT"] = str(ev.ROOT)
    sys.path.insert(0, str(ev.SNAPSHOT / "unified_retrain_src"))
    import numpy as np
    import unified.runtime as runtime
    scenario = "low_friction" if args.condition == "slippery" else "nominal"
    if args.condition == "slippery":
        rsrc = Path(runtime.__file__).read_text()
        subs = (("shape.friction = .30", "shape.friction = PAPER_V3_ROBOT_MU[env_id]"),
                ("static_friction=.30, dynamic_friction=.30", "static_friction=.15, dynamic_friction=.15"))
        for before, after in subs:
            assert rsrc.count(before) == 1, before
            rsrc = rsrc.replace(before, after)
        runtime.__dict__["PAPER_V3_ROBOT_MU"] = np.random.RandomState(20261126).uniform(0.15, 0.30, size=512).tolist()
        exec(compile(rsrc, runtime.__file__, "exec"), runtime.__dict__)
    if args.condition == "motor_0.8":
        import isaacgym  # noqa: F401  (must precede torch for legged_gym)
        from legged_gym.envs.base.legged_robot import LeggedRobot
        original = LeggedRobot._compute_torques

        def scaled(self, actions):
            return 0.8 * original(self, actions)
        LeggedRobot._compute_torques = scaled
    source = (ev.SNAPSHOT / "scripts/unified_eval.py").read_text()
    subs = [('output = run / "eval" / args.scenario', 'output = PAPER_V3_OUTPUT')]
    if args.condition.startswith("payload"):
        mass = 1.0 if args.condition == "payload_1kg" else 2.0
        subs.append(("    cfg.env.num_envs = args.num_envs\n",
                     "    cfg.env.num_envs = args.num_envs\n    cfg.domain_rand.randomize_base_mass = True\n"
                     "    cfg.domain_rand.added_mass_range = [%r, %r]\n" % (mass, mass)))
    if args.condition == "slippery":
        subs.append(("math.isclose(v, .3, abs_tol=1e-6) for v in [*ground.values(), *all_friction]",
                     "(0.15 - 1e-6 <= v <= 0.30 + 1e-6) for v in [*ground.values(), *all_friction]"))
    for before, after in subs:
        assert source.count(before) == 1, before
        source = source.replace(before, after)
    scope = dict(__name__="paper_v3_e6_eval", __file__=str(ev.SNAPSHOT / "scripts/unified_eval.py"), PAPER_V3_OUTPUT=output)
    exec(compile(source, scope["__file__"], "exec"), scope)
    scope["RUNS"] = ev.STORAGE
    sys.argv = [scope["__file__"], "--method", args.method, "--seed", str(args.seed), "--run-dir", str(run),
                "--scenario", scenario, "--checkpoint-iteration", "3000", "--num-envs", "512", "--steps", "1500",
                "--command-protocol", "v3", "--expected-code-hash", manifest["code_hash"]]
    scope["main"]()
    resolved = json.loads((output / "resolved_env.json").read_text())
    physics = json.loads((output / "physics.json").read_text())
    check = dict(randomize_base_mass=resolved["domain_rand"].get("randomize_base_mass"),
                 added_mass_range=resolved["domain_rand"].get("added_mass_range"), ground=physics.get("ground"),
                 robot_friction_min=physics.get("robot_friction_min"), robot_friction_max=physics.get("robot_friction_max"))
    if args.condition.startswith("payload"):
        assert check["randomize_base_mass"] and check["added_mass_range"] == [mass, mass], check
    with (output / "paper_v3_e6.json").open("x") as stream:
        json.dump(dict(variant=args.variant, seed=args.seed, condition=args.condition, scenario=scenario,
                       frozen_code_hash=manifest["code_hash"], wrapper_sha256=ev.sha(Path(__file__)), verified=check),
                  stream, indent=2)


if __name__ == "__main__":
    main()
