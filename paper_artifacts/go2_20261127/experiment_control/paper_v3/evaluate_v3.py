"""paper_v3 evaluator = the _method_v2 stage-2 evaluator (frozen confirm_lowfric_v1 evaluator + supplement push),
unchanged, with only the checkpoint storage root pointed at paper_v3_runs.

Output: <run>/eval_method_v2/<condition>/ (same layout as stage 2, so stage-2 analysis code applies verbatim).
"""
import importlib.util
from pathlib import Path
import sys

V2 = Path("/data/xiuze_xia/jingwen/unitree_rl_gym/runs/unified_retrain/_method_v2")
spec = importlib.util.spec_from_file_location("method_v2_evaluate", V2 / "evaluate.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)
ev.STORAGE = Path("/data/xiuze_xia/jingwen/paper_v3_runs")

if __name__ == "__main__":
    args = sys.argv[1:]
    run = Path(args[args.index("--run-dir") + 1]).resolve()
    condition = args[args.index("--condition") + 1]
    output = run / "eval_method_v2" / condition
    assert output.is_dir() and not any(output.iterdir()), output  # reserved empty by the scheduler
    (output / "eval.log").touch()
    ev.main()
