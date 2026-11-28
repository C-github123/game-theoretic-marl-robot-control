"""Frozen trainer with registered reward-only overlays and read-only diagnostics."""
import argparse
import ast
import difflib
import json
import os
from pathlib import Path
import sys

CONTROL = Path(__file__).resolve().parent
ROOT = CONTROL.parents[2]
SNAPSHOT = ROOT / "runs/unified_retrain/_control/20261113_coefficient_fix/snapshot"
EXPECTED_HASH = "2faa248cac85c99cd1ad904def46088c5ac62194fe59548a413534e2b81cfcf2"
PYTHON = Path("/data/xiuze_xia/jingwen/anaconda3/envs/unitree_rl/bin/python")
STORAGE = Path("/data/xiuze_xia/jingwen/method_v2_runs")
VARIANTS = {
    "P0_default": {},
    "V1_wide": {"sigma_rp": 0.4},
    "V2_wide_angvel": {"sigma_rp": 0.4, "w_pose_angvel": 0.25},
    "V3_wide_angvel_kappa": {"sigma_rp": 0.4, "w_pose_angvel": 0.25, "kappa": 0.5},
    "V4_wide_angvel_scale": {"sigma_rp": 0.4, "w_pose_angvel": 0.25, "adv_q_scale": 0.006},
    "C0_cooperative": {},
}
METHOD_BY_VARIANT = {name: "cooperative" if name == "C0_cooperative" else "proposed_zero_sum"
                     for name in VARIANTS}
os.environ["UNIFIED_WORKSPACE_ROOT"] = str(ROOT)
sys.path.insert(0, str(SNAPSHOT / "unified_retrain_src"))
from unified import config
from unified.provenance import sha, source_manifest


def widened(path, before, after):
    source = path.read_text()
    assert source.count(before) == 1
    changed = source.replace(before, after)
    old, new = list(ast.walk(ast.parse(source))), list(ast.walk(ast.parse(changed)))
    differences = [(a, b) for a, b in zip(old, new)
                   if isinstance(a, ast.Constant) and ast.dump(a) != ast.dump(b)]
    assert len(old) == len(new) and len(differences) == 1
    assert (differences[0][0].value, differences[0][1].value) == (9, 221)
    return changed, "".join(difflib.unified_diff(source.splitlines(True), changed.splitlines(True),
                                               fromfile=str(path), tofile="in-memory/" + path.name))


def sources():
    return (widened(SNAPSHOT / "unified_retrain_src/unified/config.py",
                    "seed not in range(1, 9)", "seed not in range(1, 221)"),
            widened(SNAPSHOT / "scripts/unified_train.py",
                    "choices=range(1, 9)", "choices=range(1, 221)"))


def verify():
    manifest = source_manifest()
    assert manifest == json.loads((SNAPSHOT / "SOURCE_MANIFEST.json").read_text())
    assert manifest["code_hash"] == EXPECTED_HASH
    return manifest


def install_config(variant):
    (cfg_source, _), _ = sources()
    exec(compile(cfg_source, config.__file__, "exec"), config.__dict__)
    original = config.build_config

    def build_config(method, seed, run, iterations=3000, num_envs=4096):
        assert method == METHOD_BY_VARIANT[variant]
        assert seed in tuple(range(101, 105)) + tuple(range(201, 221))
        assert iterations == 3000 and num_envs == 4096
        ec, tc = original(method, seed, run, iterations, num_envs)
        assert set(VARIANTS[variant]) <= set(ec["rewards_mappo"])
        ec["rewards_mappo"].update(VARIANTS[variant])
        return ec, tc

    config.build_config = build_config
    return build_config


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    args, remaining = parser.parse_known_args()
    verify()
    install_config(args.variant)
    observers = []
    import unified.runtime as runtime
    original_env = runtime.make_env

    def make_env(method, ec, tc, *positional, **keywords):
        env = original_env(method, ec, tc, *positional, **keywords)
        run = Path(tc["runner"]["zero_sum_compare_dir"]).parent
        actual_rewards = {key: getattr(env.cfg.rewards_mappo, key) for key in ec["rewards_mappo"]}
        assert actual_rewards == ec["rewards_mappo"], "Runtime reward config differs from resolved overlay"
        from q_observer import install
        observers.append(install(env, run))
        record = dict(variant=args.variant, method=method, seed=ec["seed"],
                      overrides={"rewards_mappo": VARIANTS[args.variant]},
                      resolved_rewards_mappo=ec["rewards_mappo"],
                      actual_rewards_mappo=actual_rewards,
                      launcher_sha256=sha(Path(__file__)), frozen_code_hash=EXPECTED_HASH)
        with (run / "method_v2_config.json").open("x") as stream:
            json.dump(record, stream, indent=2)
        return env

    runtime.make_env = make_env
    sys.argv = [str(SNAPSHOT / "scripts/unified_train.py")] + remaining
    (_, _), (train_source, _) = sources()
    frozen_path = SNAPSHOT / "scripts/unified_train.py"
    try:
        exec(compile(train_source, str(frozen_path), "exec"),
             {"__name__": "__main__", "__file__": str(frozen_path)})
    finally:
        for observer in observers:
            observer.close()


if __name__ == "__main__":
    main()
