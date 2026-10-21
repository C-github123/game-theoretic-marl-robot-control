"""Standalone hardware-independent Go2 zero-sum MAPPO deployment package."""

from .runtime import Go2PolicyRuntime, RuntimeOutput

__all__ = ["Go2PolicyRuntime", "RuntimeOutput"]
