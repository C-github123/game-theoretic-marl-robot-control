"""E1: evaluate V3 seeds 1-8 with the EXACT commands of the original main evaluation (scripts/unified_eval.py,
4 scenarios) and the supplement (supplement/evaluate.py --phase formal, 6 conditions).

GPU pinning comes from the paper_v3 scheduler env (UUID); PYTHONPATH is set exactly as the original runs did
(repo unified_retrain_src; supplement additionally prepends _analysis/dependency_overlay).
"""
import argparse
import os
from pathlib import Path

ROOT = Path("/data/xiuze_xia/jingwen/unitree_rl_gym")
PY = "/data/xiuze_xia/jingwen/anaconda3/envs/unitree_rl/bin/python"
LOGICAL = ROOT / "runs/unified_retrain/_paper_v3/training/V3_wide_angvel_kappa"
SUPP = ROOT / "runs/unified_retrain/_analysis/supplement"
SUPP_HASH = "42ca0b2d744f7aca10911b5491b4b383e7fa9b5bc63c4629ade210eb7c6c7749"
MAIN_SCENARIOS = ("nominal", "low_friction", "push_disturbance", "command_change")
SUPP_CONDITIONS = ("nominal", "low_friction", "command_change", "push_x1.5", "push_x2.0", "push_x2.5")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=("main", "supplement"), required=True)
    parser.add_argument("--seed", type=int, choices=range(1, 9), required=True)
    parser.add_argument("--condition", required=True)
    args = parser.parse_args()
    run = LOGICAL / ("seed_%d" % args.seed)
    common = ["--checkpoint-iteration", "3000", "--num-envs", "512", "--steps", "1500", "--command-protocol", "v3"]
    pythonpath = str(ROOT / "unified_retrain_src") + ":/data/xiuze_xia/jingwen/isaacgym/isaacgym/python"
    if args.kind == "main":
        assert args.condition in MAIN_SCENARIOS
        output = run.resolve() / "eval" / args.condition
        command = [PY, "-B", str(ROOT / "scripts/unified_eval.py"), "--method", "proposed_zero_sum", "--seed",
                   str(args.seed), "--run-dir", str(run), "--scenario", args.condition] + common + ["--expected-code-hash", SUPP_HASH]
    else:
        assert args.condition in SUPP_CONDITIONS
        output = run.resolve() / "eval_supplement" / args.condition
        pythonpath = str(ROOT / "runs/unified_retrain/_analysis/dependency_overlay") + ":" + pythonpath
        command = [PY, "-B", str(SUPP / "evaluate.py"), "--method", "proposed_zero_sum", "--seed", str(args.seed),
                   "--run-dir", str(run), "--condition", args.condition, "--phase", "formal"] + common + [
                   "--expected-code-hash", SUPP_HASH]
    assert output.is_dir() and not any(output.iterdir()), output  # reserved empty by the scheduler
    env = dict(os.environ, PYTHONPATH=pythonpath)
    env.pop("UNIFIED_QUEUE_CONTROL", None)
    log = os.open(str(output / "eval.log"), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o664)
    os.dup2(log, 1)
    os.dup2(log, 2)
    os.chdir(str(ROOT))
    os.execve(PY, command, env)


if __name__ == "__main__":
    main()
