"""Non-overridable DDS isolation guard for simulator-only command code."""

from __future__ import annotations

import socket


SIM_DDS_DOMAIN_ID = 1
SIM_DDS_INTERFACE = "lo"


def enforce_simulation_only() -> None:
    if SIM_DDS_DOMAIN_ID != 1:
        raise RuntimeError("SAFETY: MuJoCo DDS domain must be exactly 1")
    if SIM_DDS_INTERFACE != "lo":
        raise RuntimeError("SAFETY: MuJoCo DDS interface must be exactly loopback 'lo'")
    try:
        socket.if_nametoindex(SIM_DDS_INTERFACE)
    except OSError as exc:
        raise RuntimeError("SAFETY: loopback interface 'lo' is unavailable") from exc

