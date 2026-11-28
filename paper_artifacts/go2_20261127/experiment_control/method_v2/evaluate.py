"""Read-only frozen evaluator with the supplement's exact push function."""
import argparse
import ast
import difflib
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace

CONTROL = Path(__file__).resolve().parent
ROOT = CONTROL.parents[2]
REFERENCE = ROOT / "runs/unified_retrain/_confirm_lowfric_v1"
SNAPSHOT = REFERENCE / "eval_snapshot"
SUPPLEMENT = ROOT / "runs/unified_retrain/_analysis/supplement"
STORAGE = Path("/data/xiuze_xia/jingwen/method_v2_runs")
CONDITIONS = ("low_friction", "nominal", "push_x1.5")
SOURCE_HASHES = {
    str(REFERENCE / "EVAL_SOURCE_MANIFEST.json"): "70163671742d21f70266afee5b9db43d5cb52b3fef441bd154876dde743d2934",
    str(SUPPLEMENT / "evaluate.py"): "b28e99aae362843e2ddbcd71e4d3240d9c63c8a7ed453267ec69b55a6c608569",
    str(SUPPLEMENT / "protocol.json"): "01e69945ca368274479b550d8c17e95c5c88345c23e462c33e2ebeefdecfe5cc",
}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_source():
    for path, expected in SOURCE_HASHES.items():
        assert sha(path) == expected, path
    manifest = json.loads((REFERENCE / "EVAL_SOURCE_MANIFEST.json").read_text())
    assert hashlib.sha256(json.dumps(manifest["files"], sort_keys=True).encode()).hexdigest() == manifest["code_hash"]
    for relative, expected in manifest["files"].items():
        assert sha(SNAPSHOT / relative) == expected, relative
    protocol = json.loads((SUPPLEMENT / "protocol.json").read_text())
    assert protocol["pushes"]["levels"]["push_x1.5"] == dict(multiplier=1.5, vx=1.8, vy=0.9)
    return manifest


def push_function():
    tree = ast.parse((SUPPLEMENT / "evaluate.py").read_text())
    matches = [node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == "inject_push"]
    assert len(matches) == 1
    return ast.Module(body=matches, type_ignores=[])


def adapted_source():
    source = (SNAPSHOT / "scripts/unified_eval.py").read_text()
    changed = source
    substitutions = (
        ('output = run / "eval" / args.scenario', 'output = run / "eval_method_v2" / METHOD_CONDITION'),
        ('evaluation_seed=1, scenario=args.scenario,', 'evaluation_seed=1, scenario=METHOD_CONDITION,'),
        ('termination = TerminationObserver(env, output)',
         'termination = TerminationObserver(env, output)\n        install_method_push(env, v2, output)'),
    )
    for before, after in substitutions:
        assert changed.count(before) == 1, before
        changed = changed.replace(before, after)
    ast.parse(changed)
    return changed, "".join(difflib.unified_diff(source.splitlines(True), changed.splitlines(True),
        fromfile="frozen/unified_eval.py", tofile="in-memory/unified_eval.py"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", required=True)
    parser.add_argument("--method", choices=("proposed_zero_sum", "cooperative"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--condition", choices=CONDITIONS, required=True)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    assert run == STORAGE / args.variant / ("seed_%d" % args.seed)
    manifest = verify_source()
    source, diff = adapted_source()
    output = run / "eval_method_v2" / args.condition
    assert output.is_dir() and all(p.name == "eval.log" for p in output.iterdir())
    os.environ["UNIFIED_WORKSPACE_ROOT"] = str(ROOT)
    sys.path.insert(0, str(SNAPSHOT / "unified_retrain_src"))
    samples = []

    def install_method_push(env, v2, destination):
        if args.condition != "push_x1.5":
            return
        import torch
        from isaacgym import gymtorch
        namespace = dict(env=env, v2=v2, torch=torch, gymtorch=gymtorch, math=math,
                         args=SimpleNamespace(condition=args.condition), push_samples=samples,
                         protocol=json.loads((SUPPLEMENT / "protocol.json").read_text()))
        exec(compile(push_function(), str(SUPPLEMENT / "evaluate.py"), "exec"), namespace)
        function = namespace["inject_push"]
        v2.inject_formal_push = lambda unused_env, step: function(step)

    scope = dict(__name__="method_v2_frozen_eval", __file__=str(SNAPSHOT / "scripts/unified_eval.py"),
                 METHOD_CONDITION=args.condition, install_method_push=install_method_push)
    exec(compile(source, scope["__file__"], "exec"), scope)
    scope["RUNS"] = STORAGE
    sys.argv = [scope["__file__"], "--method", args.method, "--seed", str(args.seed),
                "--run-dir", str(run), "--scenario", "push_disturbance" if args.condition == "push_x1.5" else args.condition,
                "--checkpoint-iteration", "3000", "--num-envs", "512", "--steps", "1500",
                "--command-protocol", "v3", "--expected-code-hash", manifest["code_hash"]]
    scope["main"]()
    with (output / "method_v2_evaluator.json").open("x") as stream:
        json.dump(dict(variant=args.variant, condition=args.condition, frozen_code_hash=manifest["code_hash"],
                       source_hashes=SOURCE_HASHES, wrapper_sha256=sha(Path(__file__)), in_memory_diff=diff,
                       push_samples=samples, push_function="exact AST from supplement evaluate.py:inject_push"), stream, indent=2)
        stream.write("\n")
    if args.condition == "push_x1.5":
        assert [sample["step"] for sample in samples] == [100, 200, 700, 1400]


if __name__ == "__main__":
    main()
