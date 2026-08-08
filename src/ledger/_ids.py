"""Sortable unique ids for observations, runs, and vintages.

ULID-shaped (time-prefixed, lexically sortable) without an external
dependency: 12 hex chars of millisecond timestamp + 14 hex chars of
randomness. Swap for a real ULID library if collision math ever matters.
"""

from __future__ import annotations

import secrets
import time

__all__ = ["new_id"]


def new_id(prefix: str = "") -> str:
    stamp = format(int(time.time() * 1000), "012x")
    body = f"{stamp}{secrets.token_hex(7)}"
    return f"{prefix}{body}" if prefix else body
