"""CPU-only registration, storage reservation and reward-only config audit."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess

from launcher import (CONTROL, ROOT, SNAPSHOT, EXPECTED_HASH, PYTHON, STORAGE,
                      VARIANTS, METHOD_BY_VARIANT, sha, verify, sources)


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def write_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def register(path):
    checksum = path.with_suffix(".sha256")
    if not checksum.exists():
        with checksum.open("x") as stream:
            stream.write(sha(path) + "  " + path.name + "\n")
        path.chmod(0o444)
        checksum.chmod(0o444)
    assert checksum.read_text().split()[0] == sha(path)
    assert not path.stat().st_mode & 0o222
    assert not checksum.stat().st_mode & 0o222
    return sha(path)


def leaves(value, prefix=""):
    if isinstance(value, dict) and value:
        result = {}
        for key, child in sorted(value.items()):
            result.update(leaves(child, prefix + "." + key if prefix else key))
        return result
    if isinstance(value, list) and value:
        result = {}
        for index, child in enumerate(value):
            result.update(leaves(child, prefix + "[%d]" % index))
        return result
    return {prefix: value}


def describe(variant, seed, run, baseline=False):
    script = SNAPSHOT / "scripts/unified_train.py" if baseline else CONTROL / "launcher.py"
    command = [str(PYTHON), "-B", str(script), "--method", METHOD_BY_VARIANT[variant],
               "--seed", str(seed), "--run-dir", str(run), "--iterations", "3000",
               "--num-envs", "4096", "--describe"]
    if not baseline:
        command += ["--variant", variant]
    env = os.environ.copy()
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1", CUDA_VISIBLE_DEVICES="",
               UNIFIED_WORKSPACE_ROOT=str(ROOT))
    return json.loads(subprocess.check_output(command, cwd=ROOT, env=env, text=True))


def equivalence(old, new, variant, seed):
    before, after = leaves(old), leaves(new)
    assert before.keys() == after.keys()
    allowed = {"environment.seed": seed, "training.seed": seed,
               "training.runner.run_name": METHOD_BY_VARIANT[variant] + "_seed_%d" % seed}
    allowed.update({"environment.rewards_mappo." + k: v for k, v in VARIANTS[variant].items()})
    changes = []
    for key in before:
        if type(before[key]) is type(after[key]) and before[key] == after[key]:
            continue
        assert key in allowed and after[key] == allowed[key], (key, before[key], after[key])
        changes.append(dict(path=key, before=before[key], after=after[key]))
    return dict(status="PASS", variant=variant, seed=seed, leaf_count=len(before), differences=changes)


def stage2_registration(selected):
    destination = CONTROL / "STAGE2_PREREGISTRATION.md"
    if destination.exists():
        register(destination)
        return
    text = """# Stage 2 preregistration: independent method validation

Registered at {time}, before any stage 2 training or evaluation.
Selected variant: {selected}. Frozen training code hash: {code_hash}.
Stage 1 plan v2 SHA-256: {plan_hash}.
Stage 1 selection SHA-256: {selection_hash}.
Stage 1 report SHA-256: {report_hash}.

## Design

The selected variant keeps exactly the stage 1 rewards_mappo overlay: {overlay}.
All other frozen settings remain unchanged: analytic_kl_v1, 3000 iterations,
4096 environments, save_interval=500, identical networks, PPO, rewards,
normalizers, schedules and domain randomization. Each run starts from scratch.
Selected variant and C0_cooperative: seeds 201-220, n=20 each.
P0_default: seeds 201-212, n=12. Queue is seed-major, selected then C0 then P0
when applicable. If selected=P0, reuse its identical runs (40 unique runs),
H3 is not applicable and is assigned p=1 only for Holm family size accounting.
Otherwise there are 52 unique runs. No results are excluded based on outcome.

## Hypotheses and endpoints

H1 primary: selected variant has fewer low_friction falls/100 episodes than C0.
H2 secondary: selected variant has fewer push_x1.5 falls/100 episodes than C0.
H3 secondary: selected variant has fewer low_friction falls/100 episodes than P0.
Endpoint = 100 * fall_event_count / episode_count; time-limit endings are not falls.
Training seed is the unit of analysis. H1/H2 use 20 vs 20 seeds. H3 uses all
20 selected seeds versus the 12 P0 seeds, following the unpaired unequal-n
interpretation used in confirm_lowfric_v1; no paired test or common-seed subset.

## Evaluation and blinding

Do not evaluate or inspect any stage 2 evaluation outcome until ALL stage 2
training runs have completed. Then evaluate final model_3000.pt with its own
frozen normalizers, frozen confirm_lowfric_v1 evaluator and the stage 1 push
adapter. Conditions: low_friction, nominal, push_x1.5. Evaluation seed 1,
512 environments, 1500 steps, command protocol v3. Low friction is 0.30 on
ground/all robot shapes verified at runtime. Strong pushes use the frozen
supplement inject_push function (vx +/-1.8, vy +/-0.9 m/s every 2 seconds).
Nominal tracking and other metrics are descriptive only. No interim testing,
optional stopping, tuning or checkpoint selection.

## Statistical analysis

Reuse the confirm_lowfric_v1 analysis implementation. Difference = selected minus
comparator. Two-sided Monte Carlo test of absolute mean difference, 1,000,000
uniform random label permutations; independently reset NumPy default_rng to
20261122 for each hypothesis. p=(b+1)/(B+1), alpha=0.05. Use the same floating
point tie tolerance as the original implementation. H1 is supported only when
raw p<0.05 AND mean difference<0. H2/H3 form one Holm family of size 2; support
requires Holm-adjusted p<0.05 AND mean difference<0. Also report raw p-values,
permutation tail counts, Welch 95% CI (Satterthwaite df), Hedges g (pooled SD,
exact Gamma small-sample correction), and every seed's raw values. No stage 1
seed enters these tests. Report all outcomes in STAGE2_REPORT.md regardless of
significance or direction. Missing data prevent a complete confirmatory result.

## Resources and failures

Only GPUs 0, 1 and 4 are presently authorized; one of our tasks per GPU. Never
use 2,3,5,6,7 or touch other processes.
All outputs/caches/failed attempts stay under /data/xiuze_xia/jingwen/method_v2_runs.
Pause our processes and launches below 10 GiB free on /data and report.
For infrastructure failure only, archive the complete attempt and restart from
scratch exactly once with identical seed/config. Record every failure/restart
in DEVIATIONS.md. A second failure or non-infrastructure failure pauses review.
This registration is read-only with SHA-256; later deviations are appended to
DEVIATIONS.md, never edited here.
""".format(time=now(), selected=selected, code_hash=EXPECTED_HASH,
           plan_hash=sha(CONTROL / "STAGE1_PLAN_v2.md"),
           selection_hash=sha(CONTROL / "stage1_selection.json"),
           report_hash=sha(CONTROL / "STAGE1_REPORT.md"),
           overlay=json.dumps(VARIANTS[selected], sort_keys=True))
    with destination.open("x") as stream:
        stream.write(text)
    register(destination)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    manifest = verify()
    from evaluate import verify_source, SOURCE_HASHES
    eval_manifest = verify_source()
    assert shutil.disk_usage("/data").free >= 10 * 1024 ** 3
    if args.stage == 1:
        registration = CONTROL / "STAGE1_PLAN.md"
        pairs = [(variant, seed) for seed in range(101, 105) for variant in VARIANTS]
        prefix = ""
    else:
        selection = json.loads((CONTROL / "stage1_selection.json").read_text())
        selected = selection["selected_variant"]
        assert selection["status"] == "SELECTED" and selected in VARIANTS and selected != "C0_cooperative"
        assert (CONTROL / "STAGE1_REPORT.md").is_file()
        stage2_registration(selected)
        registration = CONTROL / "STAGE2_PREREGISTRATION.md"
        pairs = [(v, seed) for seed in range(201, 221)
                 for v in ([selected, "C0_cooperative"] +
                           (["P0_default"] if seed <= 212 and selected != "P0_default" else []))]
        prefix = "stage2_"
    registration_hash = register(registration)
    plan_path = CONTROL / (prefix + "run_plan.json")
    marker = CONTROL / ("STAGE2_PREFLIGHT_COMPLETE.json" if args.stage == 2 else "PREFLIGHT_COMPLETE.json")
    if marker.exists():
        saved = json.loads(marker.read_text())
        assert saved["status"] == "PASS" and saved["run_plan_sha256"] == sha(plan_path)
        print(json.dumps(saved, indent=2))
        return
    assert not plan_path.exists(), "Partial preparation needs review; no outputs will be overwritten"
    STORAGE.mkdir(parents=True, exist_ok=True)
    links = CONTROL / "training"
    links.mkdir(exist_ok=True)
    jobs, comparisons = [], []
    descriptions = CONTROL / (prefix + "described_configs")
    descriptions.mkdir(exist_ok=False)
    for variant, seed in pairs:
        physical = STORAGE / variant / ("seed_%d" % seed)
        (STORAGE / variant).mkdir(exist_ok=True)
        link = links / variant
        if not link.is_symlink():
            assert not link.exists()
            link.symlink_to(STORAGE / variant, target_is_directory=True)
        assert link.resolve() == STORAGE / variant
        run = link / physical.name
        assert not run.exists() and not run.is_symlink(), "Refusing existing run: " + str(run)
        old = describe(variant, 1, run, baseline=True)
        new = describe(variant, seed, run)
        comparison = equivalence(old, new, variant, seed)
        comparisons.append(comparison)
        write_json(descriptions / (variant + "_seed_%d.json" % seed), new)
        rewards = new["environment"]["rewards_mappo"]
        assert rewards["sigma_omega"] == .5 and rewards["q_clip"] == .03
        jobs.append(dict(order=len(jobs) + 1, variant=variant, method=METHOD_BY_VARIANT[variant],
                         seed=seed, run_dir=str(run), physical_run_dir=str(physical)))
    plan = dict(created_at=now(), stage=args.stage, count=len(jobs), jobs=jobs,
                allowed_gpus=[0, 1, 4] if args.stage == 2 else [1, 4], code_hash=EXPECTED_HASH, snapshot=str(SNAPSHOT),
                preregistration_sha256=registration_hash)
    write_json(plan_path, plan)
    write_json(CONTROL / (prefix + "config_equivalence.json"), dict(status="PASS", jobs=comparisons))
    if args.stage == 1:
        write_json(CONTROL / "code_manifest.json", manifest)
        write_json(CONTROL / "eval_source_manifest.json", dict(manifest=eval_manifest, inputs=SOURCE_HASHES))
        with (CONTROL / "launcher_seed_range.diff").open("x") as stream:
            stream.write("".join(item[1] for item in sources()))
        with (CONTROL / "DEVIATIONS.md").open("x") as stream:
            stream.write("# Deviations and implementation notes\n\n" + now() +
                         ": Seed guards widened in memory; reward-only overlays audited for every run. "
                         "sigma_angvel not found; actual frozen field sigma_omega=0.5. "
                         "No frozen files changed. P0-selection/H3 identity handling fixed before training.\n")
        write_json(CONTROL / "IMPLEMENTATION_MANIFEST.json", dict(created_at=now(),
            files={p.name: sha(p) for p in sorted(CONTROL.glob("*.py"))}))
    estimate_per_run = 350 * 1024 ** 2
    free = shutil.disk_usage("/data").free
    disk = dict(free_bytes=free, estimated_per_run_bytes=estimate_per_run,
                estimated_all_runs_bytes=estimate_per_run * len(jobs),
                pause_below_bytes=10 * 1024 ** 3,
                note="Conservative 350 MiB/run estimate; runtime disk guard remains authoritative.")
    write_json(CONTROL / (prefix + "disk_estimate.json"), disk)
    assert free - estimate_per_run * len(jobs) >= 10 * 1024 ** 3
    verify()
    result = dict(status="PASS", created_at=now(), stage=args.stage, run_count=len(jobs),
                  run_plan_sha256=sha(plan_path), registration_sha256=registration_hash,
                  code_hash=EXPECTED_HASH, config_equivalence="PASS", disk=disk)
    write_json(marker, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
