"""Stop-the-queue checks attached to real training, with no extra rollouts."""
import csv
import json
import math
from pathlib import Path

import torch

from unified.main_controller import atomic
from unified.provenance import sha


def install_checks(runner, method, seed, run, control):
    if seed != 1 or method not in ("proposed_zero_sum", "one_sided"):
        return
    settings = json.loads((control / "queue.json").read_text())
    reference = json.loads((Path(settings["snapshot"]) / "REFERENCE.json").read_text())
    baseline = {row["iteration"]: row for row in reference["proposed"]["1"]["rows"]}
    checks = run / "checks"
    checks.mkdir(exist_ok=False)
    records, q_rows = [], []
    env = runner.env
    sums = torch.zeros(6, device=env.device, dtype=torch.float64)
    errors = torch.zeros(3, device=env.device)
    samples = 0
    original_capture = env._set_reward_allocation_step_metrics

    def capture(raw, q, clip, stance, swing, total):
        nonlocal samples
        original_capture(raw, q, clip, stance, swing, total)
        if runner.current_learning_iteration >= (500 if method == "proposed_zero_sum" else 82):
            return
        a, b = ((1., -1.) if method == "proposed_zero_sum" else (2., 0.))
        sums.add_(torch.stack((q.abs().sum(), (q != 0).sum(), q.sum(), clip.sum(), stance.sum(), swing.sum())).double())
        current = torch.stack(((stance-a*q).abs().max(), (swing-b*q).abs().max(), ((stance-swing)-2*q).abs().max()))
        errors.copy_(torch.maximum(errors, current))
        samples += q.numel()
    env._set_reward_allocation_step_metrics = capture

    def publish(name, details, failures):
        result = dict(check=name, method=method, seed=seed, iteration=runner.current_learning_iteration,
                      status="FAIL" if failures else "PASS", failures=failures, **details)
        atomic(checks / (name + ".json"), result)
        print("IN_RUN_CHECK", json.dumps(result, allow_nan=False), flush=True)
        if failures:
            atomic(control / "GLOBAL_STOP_REQUEST.json", dict(run=str(run), check=name, failures=failures))
            raise RuntimeError("In-run check failed: " + name + ": " + "; ".join(failures))

    original_log = runner._log_iteration

    def log(*args, **kwargs):
        nonlocal samples
        original_log(*args, **kwargs)
        iteration = runner.current_learning_iteration
        if iteration > (500 if method == "proposed_zero_sum" else 82):
            return
        row = dict(iteration=iteration, lr_after=float(runner.alg.learning_rate),
                   reward=sum(runner.rewbuffer)/len(runner.rewbuffer) if runner.rewbuffer else None)
        records.append(row)
        totals = sums.cpu().tolist()
        maxima = errors.cpu().tolist()
        if not all(math.isfinite(x) for x in totals + maxima):
            publish("q_finite", {}, ["Non-finite q or allocation values"])
        q_row = dict(iteration=iteration, rollout_iteration=iteration-1, samples=samples,
                     q_abs_mean=totals[0]/max(samples, 1), q_nonzero_samples=int(totals[1]),
                     q_mean=totals[2]/max(samples, 1), clip_fraction=totals[3]/max(samples, 1),
                     stance_q_mean=totals[4]/max(samples, 1), swing_q_mean=totals[5]/max(samples, 1),
                     stance_error= maxima[0], swing_error=maxima[1], auxiliary_role_gap_error=maxima[2])
        q_rows.append(q_row)
        with (checks / "q_iterations.jsonl").open("a") as stream:
            stream.write(json.dumps(q_row, allow_nan=False) + "\n")
        sums.zero_()
        errors.zero_()
        samples = 0
        if method == "proposed_zero_sum" and iteration == 100:
            window = [r for r in records if 50 <= r["iteration"] <= 100]
            old = [baseline[i] for i in range(50, 101)]
            floor = lambda rows: sum(r["lr_after"] <= 1e-5*(1+1e-6) for r in rows)/len(rows)
            current_floor, old_floor = floor(window), floor(old)
            with (checks / "lr_0_100.csv").open("x", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=("completed_iteration", "zero_based_iteration", "current_lr", "main_seed1_lr"))
                writer.writeheader()
                writer.writerow(dict(completed_iteration=0, zero_based_iteration="before_first_update", current_lr=.001, main_seed1_lr=.001))
                for r in records:
                    writer.writerow(dict(completed_iteration=r["iteration"], zero_based_iteration=r["iteration"]-1,
                                         current_lr=r["lr_after"], main_seed1_lr=baseline[r["iteration"]]["lr_after"]))
            failures = ["LR floor for most of iterations 50..100 while main seed 1 did not"] if current_floor > .5 and old_floor <= .5 else []
            publish("lr_100", dict(current_floor_fraction_50_100=current_floor, main_floor_fraction_50_100=old_floor,
                                   current_lr_100=row["lr_after"], main_lr_100=baseline[100]["lr_after"],
                                   majority_threshold=.5, lower_bound=1e-5), failures)
        if method == "one_sided" and iteration == 82:
            failures = []
            if q_row["q_nonzero_samples"] == 0:
                failures.append("No nonzero q in rollout iteration 81 after warm-up")
            if max(maxima) > 1e-7:
                failures.append("Auxiliary allocation is not stance=2q, swing=0, gap=2q")
            publish("one_sided_82", dict(q=q_row, gap_definition="q contributions only; base role rewards differ"), failures)
    def guard(callback):
        def checked(*args, **kwargs):
            try:
                return callback(*args, **kwargs)
            except Exception as exc:
                stop = control / "GLOBAL_STOP_REQUEST.json"
                if not stop.exists():
                    atomic(stop, dict(run=str(run), check="in_run_check_exception", failures=[repr(exc)]))
                raise
        return checked
    runner._log_iteration = guard(log)

    original_save = runner.save

    def save(path):
        original_save(path)
        if method != "proposed_zero_sum" or runner.current_learning_iteration != 500:
            return
        checkpoint = torch.load(path, map_location="cpu")
        norms = {}
        failures = []
        if checkpoint.get("iter") != 500 or checkpoint.get("controller_mode") != "analytic_kl_v1":
            failures.append("Unexpected iteration/controller in model_500.pt")
        for name in ("prog_rms", "pose_rms"):
            fields = checkpoint.get(name, {})
            norms[name] = {k: v.tolist() if torch.is_tensor(v) else v for k, v in fields.items()}
            if not fields.get("initialized") or not all(k in fields for k in ("mean", "var")):
                failures.append(name + " is missing or not initialized")
                continue
            if not bool(torch.isfinite(fields["mean"]).all() & torch.isfinite(fields["var"]).all()):
                failures.append(name + " is nonfinite")
            if bool((fields["mean"] == 0).all()) or bool((fields["var"] == 1).all()):
                failures.append(name + " retains an initial 0/1 statistic")
        post = [r for r in q_rows if r["rollout_iteration"] > 80]
        count = sum(r["samples"] for r in post)
        nonzero = sum(r["q_nonzero_samples"] for r in post)
        clip = sum(r["clip_fraction"]*r["samples"] for r in post)/max(count, 1)
        max_error = max(max(r[k] for k in ("stance_error", "swing_error", "auxiliary_role_gap_error")) for r in post)
        if nonzero == 0:
            failures.append("q remains zero after warm-up")
        if max_error > 1e-7:
            failures.append("Proposed allocation differs from stance=+q, swing=-q")
        if clip > settings["clip_limit"]:
            failures.append("q clip fraction exceeds configured limit")
        reward = records[-1]["reward"]
        old_reward = baseline[500]["reward"]
        if reward is None or not math.isfinite(reward):
            failures.append("Nonfinite/missing training reward at iteration 500")
        elif settings["reward_ratio_min"] is not None and reward < settings["reward_ratio_min"]*old_reward:
            failures.append("Training reward below configured fraction of main seed 1")
        publish("checkpoint_500", dict(checkpoint=str(path), sha256=sha(Path(path)), normalizers=norms,
                    post_warmup_samples=count, q_nonzero_samples=nonzero, clip_fraction=clip,
                    clip_limit=settings["clip_limit"], max_allocation_error=max_error,
                    reward_500=reward, main_seed1_reward_500=old_reward,
                    reward_ratio_min=settings["reward_ratio_min"], reward_definition="mean completed joint return over last 100 episodes",
                    q_last_iteration=post[-1]), failures)
    runner.save = guard(save)
