"""One explicitly requested training run in the isolated source tree."""
import argparse
import inspect
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "unified_retrain_src"))
from unified.config import METHODS, RUNS, SOURCE, build_config
from unified.provenance import sha, source_manifest, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--seed", type=int, choices=range(1, 9), required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=3000)
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--expected-code-hash")
    parser.add_argument("--config-check", action="store_true", help="Create environment, inspect actual allocation, then exit without runner or updates")
    parser.add_argument("--describe", action="store_true", help="Print resolved configuration only; no simulator or writes")
    args = parser.parse_args()
    logical_run = Path(os.path.abspath(args.run_dir))
    if RUNS not in logical_run.parents:
        raise SystemExit("Training output must be beneath " + str(RUNS))
    run = logical_run.resolve()
    ec, tc = build_config(args.method, args.seed, run, args.iterations, args.num_envs)
    if args.describe:
        print(json.dumps(dict(environment=ec, training=tc), indent=2))
        return
    if not run.exists() or any(path.name not in ("train.log", "provenance.json", "launch.json") for path in run.iterdir()):
        raise SystemExit("Use retrain_unified.sh; run must be newly reserved with only its launch metadata/log")
    manifest = source_manifest()
    if args.expected_code_hash != manifest["code_hash"]:
        raise SystemExit("Source changed after launch planning")
    if (run / "provenance.json").exists():
        provenance = json.loads((run / "provenance.json").read_text())
        if provenance["source_sha256_manifest"] != manifest["files"] or provenance["code_hash"] != manifest["code_hash"]:
            raise SystemExit("Run provenance does not match imported source snapshot")
    write_json(run / "source_manifest.json", manifest)
    write_json(run / "unified_config.json", dict(method=args.method, seed=args.seed, environment=ec, training=tc,
                                                 formal_run=args.iterations == 3000 and args.num_envs == 4096))
    import isaacgym
    import torch
    from unified.runtime import make_env, make_runner
    from unified.main_controller import install, atomic
    from unified.allocation_guard import check_startup, install_allocation_guard

    env = make_env(args.method, ec, tc)
    observer = None
    try:
        control = Path(os.environ["UNIFIED_QUEUE_CONTROL"]) if os.environ.get("UNIFIED_QUEUE_CONTROL") else None
        startup = check_startup(env, args.method, run, control)
        if args.config_check:
            assert args.iterations == 0
            write_json(run / "CONFIG_CHECK_COMPLETE.json", dict(status="PASS", training_iterations=0,
                       runner_created=False, environment_steps=0, num_envs=env.num_envs, allocation=startup,
                       code_hash=manifest["code_hash"]))
            return
        runner = make_runner(args.method, env, tc, run)
        imports = {name: str(Path(inspect.getfile(type(instance))).resolve()) for name, instance in
                   (("runner", runner), ("algorithm", runner.alg), ("policy", runner.alg.actor_critic), ("environment", env))}
        if not all(SOURCE in Path(path).parents for path in imports.values()):
            raise RuntimeError("Training imported code outside unified_retrain_src: " + repr(imports))
        write_json(run / "import_provenance.json", imports)
        print("IMPORT_PROVENANCE", json.dumps(imports), flush=True)
        if args.method != "single_agent_ppo":
            observer = install(runner, "masq" if args.method == "masq_baseline" else "ours", args.seed, run, "analytic_kl_v1")
        else:
            assert runner.alg.controller_mode == "analytic_kl_v1"
            original_log = runner.log

            def log(locs, *positional, **keywords):
                original_log(locs, *positional, **keywords)
                atomic(run / "progress.json", dict(iteration=locs["it"]+1, learning_rate=runner.alg.learning_rate,
                                                    collection_seconds=locs["collection_time"], learning_seconds=locs["learn_time"]))
            runner.log = log
        if os.environ.get("UNIFIED_QUEUE_CONTROL"):
            from unified.in_run_checks import install_checks
            install_checks(runner, args.method, args.seed, run, Path(os.environ["UNIFIED_QUEUE_CONTROL"]))
        install_allocation_guard(runner, args.method, run, control)
        runner.learn(args.iterations, init_at_random_ep_len=True)
        assert runner.current_learning_iteration == args.iterations
        checkpoint = run / ("model_%d.pt" % args.iterations)
        state = torch.load(checkpoint, map_location="cpu")
        assert state["iter"] == args.iterations and state["controller_mode"] == "analytic_kl_v1"
        if args.method not in ("masq_baseline", "single_agent_ppo"):
            assert all(state[name]["initialized"] for name in ("prog_rms", "pose_rms"))
        if observer is not None:
            write_json(run / "termination_summary.json", observer.summary())
        write_json(run / "RUN_COMPLETE.json", dict(method=args.method, seed=args.seed, iteration=args.iterations,
                                                   checkpoint_sha256=sha(checkpoint), code_hash=manifest["code_hash"]))
    finally:
        if observer is not None:
            observer.close()
        env.gym.destroy_sim(env.sim)


if __name__ == "__main__":
    main()
