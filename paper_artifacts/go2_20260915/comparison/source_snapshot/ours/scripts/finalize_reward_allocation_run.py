#!/usr/bin/env python3
"""Validate a final checkpoint and prune only authorized redundant intermediates."""

from __future__ import annotations

import argparse
import datetime
import hashlib
from pathlib import Path

import torch


def _iteration(path: Path) -> int:
    try:
        return int(path.stem.split("_", 1)[1])
    except (IndexError, ValueError):
        return -1


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def finalize(run_dir: Path, final_iteration: int = 3000) -> dict:
    run_dir = run_dir.resolve()
    final_checkpoint = run_dir / f"model_{final_iteration}.pt"
    if not final_checkpoint.is_file():
        raise FileNotFoundError(f"missing final checkpoint: {final_checkpoint}")
    loaded = torch.load(str(final_checkpoint), map_location="cpu")
    if "model_state_dict" not in loaded:
        raise ValueError(f"invalid checkpoint without model_state_dict: {final_checkpoint}")
    checkpoint_iteration = int(loaded.get("iter", -1))
    if checkpoint_iteration < final_iteration:
        raise ValueError(
            f"checkpoint iter={checkpoint_iteration} is below target {final_iteration}"
        )

    final_hash = _sha256(final_checkpoint)
    (run_dir / "final_checkpoint_sha256.txt").write_text(
        f"{final_hash}  {final_checkpoint.name}\n", encoding="utf-8"
    )

    checkpoints = sorted(
        (path for path in run_dir.glob("model_*.pt") if _iteration(path) >= 0),
        key=_iteration,
    )
    intermediates = [path for path in checkpoints if path != final_checkpoint]
    keep = {final_checkpoint}
    if intermediates:
        latest_recovery = intermediates[-1]
        keep.add(latest_recovery)
        middle_candidates = intermediates[:-1]
        if middle_candidates:
            target = final_iteration / 2.0
            keep.add(min(middle_candidates, key=lambda path: abs(_iteration(path) - target)))

    manifest = run_dir / "deleted_checkpoints.tsv"
    new_manifest = not manifest.exists()
    with manifest.open("a", encoding="utf-8") as stream:
        if new_manifest:
            stream.write("deleted_at\tpath\tsize_bytes\tsha256\treason\n")
        for path in checkpoints:
            if path in keep:
                continue
            size = path.stat().st_size
            checksum = _sha256(path)
            deleted_at = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
            stream.write(
                f"{deleted_at}\t{path.name}\t{size}\t{checksum}\tredundant intermediate after validated final checkpoint\n"
            )
            path.unlink()

    return {
        "final_checkpoint": str(final_checkpoint),
        "final_sha256": final_hash,
        "checkpoint_iteration": checkpoint_iteration,
        "kept_checkpoints": [path.name for path in sorted(keep, key=_iteration)],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--final-iteration", type=int, default=3000)
    args = parser.parse_args()
    print(finalize(args.run_dir, args.final_iteration))


if __name__ == "__main__":
    main()
