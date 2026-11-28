"""E3 friction sweep: the stage-2 evaluator (frozen confirm_lowfric_v1 unified_eval, low_friction scenario) with ONLY
the friction value changed from 0.30 to --mu (ground static/dynamic and every robot shape), and the asserted
runtime check changed accordingly. Outputs go to paper_v3_runs/E3_friction/<variant>/seed_<s>/mu_<mu>/ (stage 2
result folders are untouched).
"""
import argparse
import os
from pathlib import Path
import importlib.util
import json
import sys

V2 = Path("/data/xiuze_xia/jingwen/unitree_rl_gym/runs/unified_retrain/_method_v2")
spec = importlib.util.spec_from_file_location("method_v2_evaluate", V2 / "evaluate.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)
OUT_ROOT = Path("/data/xiuze_xia/jingwen/paper_v3_runs/E3_friction")
MUS = (0.15, 0.20, 0.25, 0.40, 0.50, 0.60)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", required=True)
    parser.add_argument("--method", choices=("proposed_zero_sum", "cooperative"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--mu", type=float, choices=MUS, required=True)
    args = parser.parse_args()
    run = (ev.STORAGE / args.variant / ("seed_%d" % args.seed)).resolve()
    assert (run / "RUN_COMPLETE.json").exists()
    output = OUT_ROOT / args.variant / ("seed_%d" % args.seed) / ("mu_%.2f" % args.mu)
    assert output.is_dir() and not any(output.iterdir()), output  # reserved empty by the scheduler
    (output / "eval.log").touch()
    manifest = ev.verify_source()
    os.environ["UNIFIED_WORKSPACE_ROOT"] = str(ev.ROOT)
    sys.path.insert(0, str(ev.SNAPSHOT / "unified_retrain_src"))
    import unified.runtime as runtime
    rsrc = Path(runtime.__file__).read_text()
    assert rsrc.count(".30") == 3
    runtime.__dict__["PAPER_V3_MU"] = args.mu
    exec(compile(rsrc.replace(".30", "PAPER_V3_MU"), runtime.__file__, "exec"), runtime.__dict__)
    source = (ev.SNAPSHOT / "scripts/unified_eval.py").read_text()
    for before, after in (('output = run / "eval" / args.scenario', 'output = PAPER_V3_OUTPUT'),
                          ("math.isclose(v, .3, abs_tol=1e-6)", "math.isclose(v, PAPER_V3_MU, abs_tol=1e-6)")):
        assert source.count(before) == 1, before
        source = source.replace(before, after)
    scope = dict(__name__="paper_v3_e3_eval", __file__=str(ev.SNAPSHOT / "scripts/unified_eval.py"),
                 PAPER_V3_OUTPUT=output, PAPER_V3_MU=args.mu)
    exec(compile(source, scope["__file__"], "exec"), scope)
    scope["RUNS"] = ev.STORAGE
    sys.argv = [scope["__file__"], "--method", args.method, "--seed", str(args.seed), "--run-dir", str(run),
                "--scenario", "low_friction", "--checkpoint-iteration", "3000", "--num-envs", "512", "--steps", "1500",
                "--command-protocol", "v3", "--expected-code-hash", manifest["code_hash"]]
    scope["main"]()
    physics = json.loads((output / "physics.json").read_text())
    values = list(physics["ground"].values()) + [physics["robot_friction_min"], physics["robot_friction_max"]]
    assert all(abs(v - args.mu) < 1e-6 for v in values), values
    with (output / "paper_v3_e3.json").open("x") as stream:
        json.dump(dict(variant=args.variant, seed=args.seed, mu=args.mu, frozen_code_hash=manifest["code_hash"],
                       wrapper_sha256=ev.sha(Path(__file__)), verified_friction_values=values), stream, indent=2)


if __name__ == "__main__":
    main()
