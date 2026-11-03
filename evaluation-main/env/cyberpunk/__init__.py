"""Cyberpunk 2077 environment infrastructure."""

__all__ = ["CyberpunkBridge", "CyberpunkEnv"]


def __getattr__(name):
    if name == "CyberpunkBridge":
        from .cet_bridge import CyberpunkBridge

        return CyberpunkBridge
    if name == "CyberpunkEnv":
        from .cyberpunk_env import CyberpunkEnv

        return CyberpunkEnv
    raise AttributeError(name)
