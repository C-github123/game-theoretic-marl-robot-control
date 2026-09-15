#!/usr/bin/env python3
"""Export an adapted checkpoint without touching original deployment policies."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys

import torch


TRAINING_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TRAINING_ROOT))

from rsl_rl_marl.modules import MultiAgentActorCritic  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    checkpoint_path = args.checkpoint.resolve(strict=True)
    provenance_path = checkpoint_path.parent / "SIM2REAL_SAFE_FINETUNE_provenance.json"
    with provenance_path.resolve(strict=True).open() as stream:
        provenance = json.load(stream)
    if provenance.get("label") != "SIM2REAL_SAFE_FINETUNE":
        raise RuntimeError("checkpoint provenance is not SIM2REAL_SAFE_FINETUNE")

    checkpoint = torch.load(str(checkpoint_path), map_location="cpu")
    actor_critic = MultiAgentActorCritic(
        num_actor_obs=54,
        num_critic_obs=54,
        num_actions=12,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
        init_noise_std=1.0,
    )
    actor_critic.load_state_dict(checkpoint["model_state_dict"], strict=True)
    actor_critic.eval()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    swing_path = output_dir / "policy_swing.pt"
    stance_path = output_dir / "policy_stance.pt"
    torch.jit.script(copy.deepcopy(actor_critic.swing_actor)).save(str(swing_path))
    torch.jit.script(copy.deepcopy(actor_critic.stance_actor)).save(str(stance_path))

    probe = torch.linspace(-1.0, 1.0, 54).view(1, 54)
    with torch.no_grad():
        swing_error = torch.max(
            torch.abs(actor_critic.swing_actor(probe) - torch.jit.load(str(swing_path))(probe))
        ).item()
        stance_error = torch.max(
            torch.abs(actor_critic.stance_actor(probe) - torch.jit.load(str(stance_path))(probe))
        ).item()
    manifest = {
        "label": "SIM2REAL_SAFE_FINETUNE",
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256(checkpoint_path),
        "checkpoint_iteration": int(checkpoint.get("iter", -1)),
        "source_checkpoint_sha256": provenance["source_checkpoint_sha256"],
        "margin_rad": provenance["margin_rad"],
        "ablation": provenance["ablation"],
        "learning_rate": provenance["learning_rate"],
        "policy_swing_sha256": sha256(swing_path),
        "policy_stance_sha256": sha256(stance_path),
        "max_export_error": max(swing_error, stance_error),
        "real_lowcmd": "DISABLED",
    }
    with (output_dir / "SIM2REAL_SAFE_FINETUNE_manifest.json").open("w") as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print("SIM2REAL_SAFE_FINETUNE_EXPORT " + json.dumps(manifest, sort_keys=True))


if __name__ == "__main__":
    main()

