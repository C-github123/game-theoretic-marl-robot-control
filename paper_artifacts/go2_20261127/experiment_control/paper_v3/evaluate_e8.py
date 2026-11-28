"""E8 evaluator = the stage-2 evaluator (_method_v2/evaluate.py) with two in-memory changes only:
(1) the --method argument check additionally accepts the three frozen allocation methods;
(2) the checkpoint storage root is the E8 storage directory.
Output layout is identical to stage 2: <run>/eval_method_v2/<condition>/.
"""
from pathlib import Path
import sys

V2 = Path("/data/xiuze_xia/jingwen/unitree_rl_gym/runs/unified_retrain/_method_v2")
STORAGE_E8 = Path("/data2/xiuze_xia/jingwen/paper_v3_runs_e8")
OLD = 'choices=("proposed_zero_sum", "cooperative")'
NEW = 'choices=("proposed_zero_sum", "cooperative", "same_sign", "reversed", "one_sided")'
source = (V2 / "evaluate.py").read_text()
assert source.count(OLD) == 1, "stage-2 evaluator changed"
scope = {"__name__": "method_v2_evaluate_e8", "__file__": str(V2 / "evaluate.py")}
exec(compile(source.replace(OLD, NEW), scope["__file__"], "exec"), scope)
scope["STORAGE"] = STORAGE_E8

if __name__ == "__main__":
    args = sys.argv[1:]
    run = Path(args[args.index("--run-dir") + 1]).resolve()
    assert STORAGE_E8 in run.parents, run
    condition = args[args.index("--condition") + 1]
    output = run / "eval_method_v2" / condition
    assert output.is_dir() and not any(output.iterdir()), output  # reserved empty by the scheduler
    (output / "eval.log").touch()
    scope["main"]()
