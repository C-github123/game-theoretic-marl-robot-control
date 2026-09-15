#!/usr/bin/env python3
"""Audit B2 checkpoints, fixed learning rates, provenance, and training trends."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


FORMAL_SHA = "0c22159ffabca993d689514402b066439d41cab55aea036a5bf184456464766e"
B500_SHA = "2845b1e2dfa42e3cfe90a339540eaa712e77a697dc4328e839b751e5964d1769"
ITERATIONS = (250, 500, 750, 1000, 1250, 1500)
TAGS = {
    "physical_target_violation_rate": "Episode/sim2real_physical_target_violation_rate",
    "raw_target_violation_rate": "Episode/sim2real_raw_target_violation_rate",
    "smooth_limiter_intervention_rate": "Episode/sim2real_smooth_limiter_intervention_rate",
    "fall_rate": "Episode/sim2real_fall_rate",
    "mean_vx": "Episode/sim2real_mean_vx",
    "vx_tracking_error": "Episode/sim2real_vx_tracking_error",
    "nominal_reward": "Train/mean_reward",
}


def sha256(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--formal-checkpoint", type=Path, required=True)
    parser.add_argument("--b500-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--window", type=int, default=50)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve(strict=True)
    provenance = json.loads(
        (run_dir / "SIM2REAL_SAFE_B2_provenance.json").read_text()
    )
    if provenance["label"] != "SIM2REAL_SAFE_B2":
        raise RuntimeError("unexpected B2 provenance label")
    event_files = list(run_dir.glob("events.out.tfevents.*"))
    if len(event_files) != 1:
        raise RuntimeError(f"expected one B2 event file, found {len(event_files)}")
    accumulator = EventAccumulator(str(event_files[0])).Reload()

    rows = []
    for iteration in ITERATIONS:
        path = run_dir / f"model_{iteration}.pt"
        checkpoint = torch.load(str(path.resolve(strict=True)), map_location="cpu")
        lrs = {
            key: [float(group["lr"]) for group in checkpoint[key]["param_groups"]]
            for key in (
                "swing_optimizer_state_dict",
                "stance_optimizer_state_dict",
                "critic_optimizer_state_dict",
            )
        }
        if int(checkpoint["iter"]) != iteration:
            raise RuntimeError(f"{path} has iter={checkpoint['iter']}")
        if any(value != [3.0e-5] for value in lrs.values()):
            raise RuntimeError(f"{path} learning rates changed: {lrs}")
        row = {
            "label": "SIM2REAL_SAFE_B2",
            "iteration": iteration,
            "checkpoint": str(path.resolve()),
            "checkpoint_sha256": sha256(path),
            "swing_lr": lrs["swing_optimizer_state_dict"][0],
            "stance_lr": lrs["stance_optimizer_state_dict"][0],
            "critic_lr": lrs["critic_optimizer_state_dict"][0],
        }
        start = max(0, iteration - args.window)
        for name, tag in TAGS.items():
            values = [
                float(event.value)
                for event in accumulator.Scalars(tag)
                if start <= event.step < iteration
            ]
            if len(values) != iteration - start:
                raise RuntimeError(
                    f"{tag} has {len(values)} values in [{start}, {iteration})"
                )
            row[f"{name}_last_{args.window}"] = mean(values)
        rows.append(row)

    source_sha = sha256(args.formal_checkpoint.resolve(strict=True))
    b500_sha = sha256(args.b500_checkpoint.resolve(strict=True))
    if source_sha != FORMAL_SHA or b500_sha != B500_SHA:
        raise RuntimeError(
            f"protected checkpoint hash mismatch: source={source_sha}, b500={b500_sha}"
        )
    payload = {
        "label": "SIM2REAL_SAFE_B2",
        "run_dir": str(run_dir),
        "fixed_learning_rate_verified": True,
        "checkpoint_interval": 250,
        "window": args.window,
        "source_checkpoint_sha256_after": source_sha,
        "b500_checkpoint_sha256_after": b500_sha,
        "source_and_b500_unchanged": True,
        "checkpoints": rows,
        "real_lowcmd": "DISABLED",
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "SIM2REAL_SAFE_B2_training_audit.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    with (args.output_dir / "SIM2REAL_SAFE_B2_training_audit.csv").open(
        "w", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
