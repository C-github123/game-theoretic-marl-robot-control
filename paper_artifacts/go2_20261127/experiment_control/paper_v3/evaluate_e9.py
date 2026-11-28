"""E9 evaluator = the stage-2 evaluator (_method_v2/evaluate.py) with two in-memory changes only:
(1) the --method argument check additionally accepts the frozen method single_agent_ppo;
(2) the checkpoint storage root is the E9 storage directory.
Output layout is identical to stage 2: <run>/eval_method_v2/<condition>/.

With --smoke (evaluator test on an existing benchmark checkpoint, not an E9 outcome) the storage root is
<E9 storage>/_smoke.
"""
from pathlib import Path
import sys

V2 = Path("/data/xiuze_xia/jingwen/unitree_rl_gym/runs/unified_retrain/_method_v2")
STORAGE_E9 = Path("/data2/xiuze_xia/jingwen/paper_v3_runs_e9")
OLD = 'choices=("proposed_zero_sum", "cooperative")'
NEW = 'choices=("proposed_zero_sum", "cooperative", "single_agent_ppo")'
source = (V2 / "evaluate.py").read_text()
assert source.count(OLD) == 1, "stage-2 evaluator changed"
scope = {"__name__": "method_v2_evaluate_e9", "__file__": str(V2 / "evaluate.py")}
exec(compile(source.replace(OLD, NEW), scope["__file__"], "exec"), scope)

if __name__ == "__main__":
    smoke = "--smoke" in sys.argv
    if smoke:
        sys.argv.remove("--smoke")
    storage = STORAGE_E9 / "_smoke" if smoke else STORAGE_E9
    scope["STORAGE"] = storage
    args = sys.argv[1:]
    assert args[args.index("--method") + 1] == "single_agent_ppo"
    run = Path(args[args.index("--run-dir") + 1]).resolve()
    assert storage in run.parents and (smoke or "_smoke" not in run.parts), run
    condition = args[args.index("--condition") + 1]
    output = run / "eval_method_v2" / condition
    assert output.is_dir() and not any(output.iterdir()), output  # reserved empty by the scheduler
    (output / "eval.log").touch()
    scope["main"]()
