#!/usr/bin/env python3
"""Conservative storage estimate for the 30-run formal experiment."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from rsl_rl_marl.modules import MultiAgentActorCritic


def estimate(runs: int, kept_checkpoints: int, active_workers: int) -> dict:
    model = MultiAgentActorCritic(
        num_actor_obs=54,
        num_critic_obs=54,
        num_actions=12,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    parameter_bytes = sum(
        parameter.numel() * parameter.element_size()
        for parameter in model.parameters()
    )
    # Model parameters plus two Adam moment tensors and conservative serialization overhead.
    estimated_checkpoint_bytes = parameter_bytes * 3 + 2 * 1024**2
    retained_checkpoint_bytes = runs * kept_checkpoints * estimated_checkpoint_bytes
    transient_checkpoint_bytes = active_workers * estimated_checkpoint_bytes
    structured_results_and_logs_bytes = runs * 256 * 1024**2
    estimated_total_bytes = (
        retained_checkpoint_bytes
        + transient_checkpoint_bytes
        + structured_results_and_logs_bytes
    )
    return {
        "runs": runs,
        "kept_checkpoints_per_run": kept_checkpoints,
        "active_workers": active_workers,
        "model_parameter_bytes": parameter_bytes,
        "estimated_checkpoint_bytes": estimated_checkpoint_bytes,
        "retained_checkpoint_bytes": retained_checkpoint_bytes,
        "transient_checkpoint_bytes": transient_checkpoint_bytes,
        "structured_results_and_logs_bytes": structured_results_and_logs_bytes,
        "estimated_total_bytes": estimated_total_bytes,
        "estimated_total_gib": estimated_total_bytes / 1024**3,
        "minimum_free_space_gib": 10,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--kept-checkpoints", type=int, default=3)
    parser.add_argument("--active-workers", type=int, default=1)
    parser.add_argument("--markdown", type=Path)
    args = parser.parse_args()
    result = estimate(args.runs, args.kept_checkpoints, args.active_workers)
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(
            "\n".join(
                [
                    "# Formal experiment storage estimate",
                    "",
                    f"- Runs: {result['runs']}",
                    f"- Retained checkpoints per successful run: {result['kept_checkpoints_per_run']}",
                    f"- Estimated checkpoint size: {result['estimated_checkpoint_bytes'] / 1024**2:.2f} MiB",
                    f"- Conservative logs/results allowance: {result['structured_results_and_logs_bytes'] / 1024**3:.2f} GiB",
                    f"- Estimated total experiment storage: {result['estimated_total_gib']:.2f} GiB",
                    "- Required filesystem safety reserve: 10 GiB",
                    "",
                    "This is a model-structure estimate because no historical checkpoint is present locally. The launcher rechecks actual free space before every run and stops launching new runs below the reserve.",
                    "",
                ]
            ),
            encoding="utf-8",
        )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()

