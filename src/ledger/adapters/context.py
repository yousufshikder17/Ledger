"""The context handed to adapters at configure() time (spec §3.2).

The context is how the core keeps adapters honest without trusting them:
writes go through the guarded store handle (lookahead-validated, spec §3.6),
secrets come from a handle rather than the environment, and rate limiting is
core-supplied so provider terms are respected uniformly (spec §3.2 rule 5).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

__all__ = ["AdapterContext", "RateLimiter", "SecretsHandle"]


class SecretsHandle(Protocol):
    """Read-only access to named secrets (API keys). Adapters never read
    credentials from the environment directly."""

    def get(self, name: str) -> str | None: ...


class RateLimiter(Protocol):
    """Core-supplied limiter; adapters declare limits, the core enforces them."""

    async def acquire(self, key: str, *, cost: int = 1) -> None: ...


@dataclass(frozen=True, kw_only=True, slots=True)
class AdapterContext:
    adapter_id: str
    run_id: str
    data_dir: Path
    logger: logging.Logger
    secrets: SecretsHandle | None = None
    rate_limiter: RateLimiter | None = None
    #: Injectable clock for deterministic tests (spec §6.6).
    clock: Callable[[], datetime] = field(default=lambda: datetime.now(UTC))
