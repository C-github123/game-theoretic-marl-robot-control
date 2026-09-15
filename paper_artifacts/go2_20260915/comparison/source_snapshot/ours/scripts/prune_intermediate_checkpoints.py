#!/usr/bin/env python3
"""Audit and optionally delete only verified pre-3000 training checkpoints."""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import torch


GROUPS = (
    "cooperative", "same_sign", "one_sided", "asymmetric_non_zero_sum",
    "proposed_zero_sum", "reversed_zero_sum",
)
SEEDS = (1, 2, 3, 4, 5)
MODEL_PATTERN = re.compile(r"^model_(\d+)\.pt$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--timestamp")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_text(path: Path, text: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def atomic_tsv(path: Path, fields, rows) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def tree_size(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def checkpoint_iteration(path: Path) -> int:
    try:
        value = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        value = torch.load(path, map_location="cpu")
    if not isinstance(value, dict):
        raise ValueError(f"checkpoint is not a mapping: {path}")
    return int(value.get("iter", -1))


def v2_hashes(run_root: Path) -> Dict[Tuple[str, int], str]:
    path = run_root / "evaluation_v2" / "checkpoint_manifest.tsv"
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    result = {
        (row["group"], int(row["training_seed"])): row["checkpoint_sha256"]
        for row in rows
    }
    if len(result) != 30:
        raise ValueError("v2 checkpoint manifest does not contain 30 unique entries")
    return result


def validate_final_checkpoints(run_root: Path) -> List[Dict[str, object]]:
    expected_hashes = v2_hashes(run_root)
    rows: List[Dict[str, object]] = []
    for group in GROUPS:
        for seed in SEEDS:
            directory = (run_root / "runs" / group / f"seed_{seed}").resolve()
            if not (directory / "RUN_COMPLETE").is_file():
                raise ValueError(f"RUN_COMPLETE absent: {directory}")
            checkpoint = directory / "model_3000.pt"
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            iteration = checkpoint_iteration(checkpoint)
            digest = sha256_file(checkpoint)
            recorded_path = directory / "final_checkpoint_sha256.txt"
            recorded = recorded_path.read_text(encoding="utf-8").split()[0]
            if iteration != 3000 or digest != recorded or digest != expected_hashes[(group, seed)]:
                raise ValueError(f"final checkpoint validation failed: {checkpoint}")
            rows.append(
                {
                    "group": group,
                    "training_seed": seed,
                    "checkpoint_path": str(checkpoint),
                    "checkpoint_iteration": iteration,
                    "checkpoint_sha256": digest,
                    "size_bytes": checkpoint.stat().st_size,
                    "run_complete": 1,
                }
            )
    if len(rows) != 30:
        raise AssertionError("expected 30 final checkpoints")
    return rows


def candidates(run_root: Path, valid_finals: List[Dict[str, object]]) -> List[Dict[str, object]]:
    valid_dirs = {str(Path(row["checkpoint_path"]).parent) for row in valid_finals}
    rows: List[Dict[str, object]] = []
    for group in GROUPS:
        for seed in SEEDS:
            directory = (run_root / "runs" / group / f"seed_{seed}").resolve()
            if str(directory) not in valid_dirs:
                continue
            for path in sorted(directory.glob("model_*.pt")):
                match = MODEL_PATTERN.fullmatch(path.name)
                if match is None:
                    continue
                iteration = int(match.group(1))
                if iteration >= 3000:
                    continue
                if path.resolve().parent != directory:
                    raise ValueError(f"checkpoint candidate escapes run directory: {path}")
                rows.append(
                    {
                        "group": group,
                        "training_seed": seed,
                        "checkpoint_iteration": iteration,
                        "checkpoint_path": str(path.resolve()),
                        "checkpoint_sha256": sha256_file(path),
                        "size_bytes": path.stat().st_size,
                        "deletion_reason": "verified intermediate iteration below 3000",
                    }
                )
    return rows


def main() -> None:
    args = parse_args()
    run_root = args.run_root.expanduser().resolve()
    if run_root.name != "reward_allocation_full_20260827_211633":
        raise ValueError("refusing to operate on an unexpected run root")
    reports = run_root.parents[1] / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    timestamp = args.timestamp or datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    disk_before = shutil.disk_usage(run_root)
    du_before = tree_size(run_root)
    finals = validate_final_checkpoints(run_root)
    prune_rows = candidates(run_root, finals)
    release = sum(int(row["size_bytes"]) for row in prune_rows)
    final_manifest = reports / f"final_checkpoint_sha256_before_prune_{timestamp}.tsv"
    prune_manifest = reports / f"intermediate_checkpoint_prune_manifest_{timestamp}.tsv"
    plan = reports / f"intermediate_checkpoint_prune_plan_{timestamp}.md"
    atomic_tsv(final_manifest, tuple(finals[0]), finals)
    atomic_tsv(prune_manifest, tuple(prune_rows[0]) if prune_rows else (
        "group", "training_seed", "checkpoint_iteration", "checkpoint_path",
        "checkpoint_sha256", "size_bytes", "deletion_reason",
    ), prune_rows)
    atomic_text(
        plan,
        "# Intermediate checkpoint prune plan\n\n"
        f"Timestamp: {timestamp}\n\n"
        f"Validated final checkpoints: {len(finals)}/30 (readable, iter=3000, RUN_COMPLETE, recorded/v2 SHA256 match).\n\n"
        f"Exact deletion candidates: {len(prune_rows)} files, all named model_<iteration>.pt with iteration < 3000 inside validated run directories.\n\n"
        f"Estimated release: {release} bytes.\n\n"
        f"Filesystem free before: {disk_before.free} bytes. Run-root size before: {du_before} bytes.\n\n"
        "Preserved: all model_3000.pt files, final hashes, scalar histories, TensorBoard events, configs, logs, commands, evaluation data, CSVs, and manifests.\n",
    )
    if not args.apply:
        print(f"dry-run: {len(prune_rows)} candidates, {release} bytes; plan={plan}")
        return

    deleted: List[Dict[str, object]] = []
    for row in prune_rows:
        path = Path(str(row["checkpoint_path"]))
        match = MODEL_PATTERN.fullmatch(path.name)
        if match is None or int(match.group(1)) >= 3000:
            raise ValueError(f"refusing unexpected deletion target: {path}")
        expected_parent = (run_root / "runs" / str(row["group"]) / f"seed_{row['training_seed']}").resolve()
        if path.resolve().parent != expected_parent:
            raise ValueError(f"refusing target outside exact validated run: {path}")
        if sha256_file(path) != row["checkpoint_sha256"]:
            raise ValueError(f"intermediate checkpoint changed after manifest: {path}")
        path.unlink()
        deleted.append(row)

    finals_after = validate_final_checkpoints(run_root)
    if [row["checkpoint_sha256"] for row in finals_after] != [row["checkpoint_sha256"] for row in finals]:
        raise AssertionError("a final checkpoint hash changed during pruning")
    disk_after = shutil.disk_usage(run_root)
    du_after = tree_size(run_root)
    remaining_intermediates = candidates(run_root, finals_after)
    result = reports / f"intermediate_checkpoint_prune_result_{timestamp}.md"
    atomic_text(
        result,
        "# Intermediate checkpoint prune result\n\n"
        f"Timestamp: {timestamp}\n\n"
        f"Deleted: {len(deleted)} verified intermediate checkpoints ({sum(int(row['size_bytes']) for row in deleted)} bytes by manifest).\n\n"
        f"Remaining eligible intermediate checkpoints: {len(remaining_intermediates)}.\n\n"
        f"Retained/revalidated final checkpoints: {len(finals_after)}/30; all remain readable at iter=3000 with unchanged SHA256.\n\n"
        f"Filesystem free before/after: {disk_before.free} / {disk_after.free} bytes.\n\n"
        f"Run-root bytes before/after: {du_before} / {du_after}.\n\n"
        f"Plan: `{plan}`\n\nManifest: `{prune_manifest}`\n\nFinal checkpoint hashes: `{final_manifest}`\n",
    )
    print(
        f"deleted={len(deleted)} released_manifest_bytes={release} "
        f"finals_valid={len(finals_after)} free_before={disk_before.free} "
        f"free_after={disk_after.free} result={result}"
    )


if __name__ == "__main__":
    main()
