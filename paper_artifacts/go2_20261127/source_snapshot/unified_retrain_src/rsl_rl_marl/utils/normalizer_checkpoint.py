"""Portable environment score-normalizer checkpoints (EMA or Welford)."""
import math
import warnings

import torch


def normalizer_state(env):
    result = {}
    for name in ("prog_rms", "pose_rms"):
        rms = getattr(env, name, None)
        if rms is None:
            continue
        state = {"type": type(rms).__name__}
        for field in ("mean", "var", "initialized", "count", "decay", "eps"):
            if hasattr(rms, field):
                value = getattr(rms, field)
                state[field] = value.detach().cpu().clone() if torch.is_tensor(value) else value
        result[name] = state
    return result


def restore_normalizers(env, checkpoint, strict=False):
    missing = []
    pending = []
    for name in ("prog_rms", "pose_rms"):
        rms = getattr(env, name, None)
        if rms is None:
            continue
        if name not in checkpoint:
            missing.append(name)
            continue
        state = checkpoint[name]
        required = ("mean", "var", "initialized") if hasattr(rms, "initialized") else ("mean", "var", "count")
        if any(field not in state for field in required):
            raise ValueError("Incomplete normalizer state for " + name)
        if "type" in state and state["type"] != type(rms).__name__:
            raise ValueError("Normalizer type mismatch for " + name)
        values = {}
        for field in ("mean", "var", "count"):
            if field not in state:
                continue
            current = getattr(rms, field)
            value = torch.as_tensor(state[field], device=current.device, dtype=current.dtype).detach().clone()
            if value.shape != current.shape or not bool(torch.isfinite(value).all()):
                raise ValueError("Invalid " + name + "." + field)
            if field in ("var", "count") and bool((value < 0).any()):
                raise ValueError("Negative " + name + "." + field)
            values[field] = value
        if "initialized" in state:
            if not isinstance(state["initialized"], bool):
                raise ValueError("initialized must be bool for " + name)
            values["initialized"] = state["initialized"]
        for field in ("decay", "eps"):
            if field in state:
                value = float(state[field])
                if not math.isfinite(value) or (field == "eps" and value <= 0) or (field == "decay" and not 0 <= value < 1):
                    raise ValueError("Invalid " + name + "." + field)
                values[field] = value
        pending.append((rms, values))
    if missing:
        message = "Checkpoint has no saved training state for: " + ", ".join(missing)
        if strict:
            raise ValueError(message)
        warnings.warn(message + "; retaining current normalizers (legacy checkpoint).", RuntimeWarning)
    for rms, values in pending:
        for field, value in values.items():
            setattr(rms, field, value)

