"""Tracks which on-demand model the local server currently holds in VRAM.

Only one large model fits in 16 GB, so the server (llama-swap) unloads one model to load another.
The first call after a change is marked ``swapped`` and its load time is estimated as the call's
latency minus the server-reported prompt and generation time.
"""

from __future__ import annotations


class ModelResidency:
    def __init__(self, always_resident: set[str] | None = None) -> None:
        self.always_resident = set(always_resident or ())
        self.current: str | None = None
        self.swaps = 0

    def note(self, model_key: str) -> bool:
        """Record a call to ``model_key``; return True if it required loading that model."""
        if model_key in self.always_resident:
            return False
        if model_key == self.current:
            return False
        self.current = model_key
        self.swaps += 1
        return True

    @staticmethod
    def estimate_swap_ms(
        latency_ms: float, prompt_ms: float | None, generation_ms: float | None
    ) -> float | None:
        if prompt_ms is None or generation_ms is None:
            return None
        return max(0.0, latency_ms - prompt_ms - generation_ms)
