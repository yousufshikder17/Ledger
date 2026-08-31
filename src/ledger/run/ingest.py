"""Ingestion runner - the assembly of adapter -> guard -> store (spec 2.2).

Every part existed; this module is the orchestration that connects them:

1. resolve an installed adapter by entry-point name;
2. ``configure()`` it with the ``research.toml`` section and an
   :class:`AdapterContext`;
3. pull observations (``backfill`` over a window, or forward ``poll``);
4. pass every row through :class:`LookaheadGuard` - the only route into the
   store (:class:`ValidatedObservation`, spec 3.6);
5. append via ``DataStore.write`` (idempotent per observation_id).

A single rejected row aborts the batch loudly (rejected, not stored -
spec 3.6); re-running after fixing config resumes safely because writes
are idempotent.

Config shape (``research.toml``):

.. code-block:: toml

    [ingest]
    store_path = "data/ledger.duckdb"

    [[ingest.adapters]]
    name = "fred"
    mode = "backfill"            # or "poll" (default)
    window_start = 2020-01-01T00:00:00Z   # required for backfill
    window_end = 2026-01-01T00:00:00Z
    [ingest.adapters.config]
    series = ["UNRATE"]

Secrets come from the environment through the core-supplied handle
(``LEDGER_SECRET_<NAME>``) so adapter code never reads ``os.environ``
directly (spec 3.2).
"""

from __future__ import annotations

import logging
import os
import tomllib
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ledger._ids import new_id
from ledger.adapters.base import Adapter, TimeWindow
from ledger.adapters.context import AdapterContext, SecretsHandle
from ledger.adapters.discovery import discover_adapters, load_adapter_manifest
from ledger.adapters.manifest import AdapterManifest, ManifestError
from ledger.guard.lookahead import IngestMode, LookaheadGuard
from ledger.store.duckdb_store import DuckDBDataStore
from ledger.store.interface import DataStore, WriteReceipt

__all__ = [
    "AdapterSpec",
    "EnvSecrets",
    "IngestConfig",
    "IngestError",
    "IngestResult",
    "load_ingest_config",
    "run_ingest",
]

_LOG = logging.getLogger("ledger.ingest")


class IngestError(RuntimeError):
    """The ingestion run cannot proceed (unknown adapter, bad config)."""


class EnvSecrets:
    """A :class:`SecretsHandle` bridging environment variables. Adapters ask
    for ``secrets.get("fred_api_key")``; the core resolves
    ``LEDGER_SECRET_FRED_API_KEY``."""

    def __init__(self, prefix: str = "LEDGER_SECRET_") -> None:
        self._prefix = prefix

    def get(self, name: str) -> str | None:
        return os.environ.get(self._prefix + name.upper())


class AdapterSpec(BaseModel):
    """One ``[[ingest.adapters]]`` table."""

    model_config = ConfigDict(extra="forbid")

    #: Installed adapter entry-point name under ``ledger.adapters``.
    name: str
    #: BACKFILL pulls history over a window; POLL is the incremental pull.
    mode: Literal["backfill", "poll"] = "poll"
    #: Half-open ``[start, end)``, tz-aware; backfill requires both bounds.
    window_start: datetime | None = None
    window_end: datetime | None = None
    #: Opaque adapter-specific configuration handed to ``configure()``.
    config: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _window_complete(self) -> AdapterSpec:
        if (self.mode == "backfill") != (self.window_start is not None):
            raise ValueError(
                f"adapter {self.name!r}: backfill requires both window_start and "
                "window_end; poll takes neither"
            )
        return self


class IngestConfig(BaseModel):
    """The ``[ingest]`` section of ``research.toml``."""

    model_config = ConfigDict(extra="forbid")

    store_path: Path
    adapters: list[AdapterSpec] = Field(min_length=1)


def load_ingest_config(path: Path) -> IngestConfig:
    """Parse and validate a ``research.toml``."""
    with path.open("rb") as fh:
        data = tomllib.load(fh)
    try:
        section = data["ingest"]
    except KeyError as exc:
        raise IngestError(f"{path} has no [ingest] section") from exc
    return IngestConfig.model_validate(section)


@dataclass(frozen=True, kw_only=True, slots=True)
class IngestResult:
    """Per-adapter outcome of one ingestion run."""

    adapter: str
    mode: str
    receipt: WriteReceipt


def _resolve_adapter_class(name: str) -> type[Adapter]:
    """Entry-point lookup (spec 3.1). Overridable via ``registry`` in tests."""
    for discovered in discover_adapters():
        if discovered.name == name:
            return discovered.load()
    raise IngestError(
        f"no installed adapter named {name!r} (see `ledger adapters`; plugins "
        f"register under the ledger.adapters entry-point group)"
    )


def _manifest_for(
    cls: type[Adapter],
    *,
    name: str,
    manifests: Mapping[str, Any] | None,
) -> AdapterManifest:
    """Manifest lookup: explicit override first, then the adapter package's
    ``manifest.toml`` (loaded without importing adapter code, spec 3.1)."""
    if manifests is not None and name in manifests:
        return cast(AdapterManifest, manifests[name])
    try:
        return load_adapter_manifest(cls.__module__)
    except (ManifestError, FileNotFoundError, ModuleNotFoundError) as exc:
        raise IngestError(
            f"adapter {name!r} has no readable manifest.toml in its package "
            f"({cls.__module__}) and none was supplied explicitly"
        ) from exc


async def run_ingest(
    cfg: IngestConfig,
    *,
    run_id: str | None = None,
    store: DataStore | None = None,
    secrets: SecretsHandle | None = None,
    registry: Mapping[str, type[Adapter]] | None = None,
    manifests: Mapping[str, Any] | None = None,
    logger: logging.Logger | None = None,
    now: datetime | None = None,
) -> list[IngestResult]:
    """Execute every configured adapter pull. ``store``/``secrets``/
    ``registry`` are injection seams for tests; production callers pass only
    the config."""
    run_id = run_id or new_id("run-")
    own_store = store is None
    store = store or DuckDBDataStore(cfg.store_path)
    secrets = secrets or EnvSecrets()
    logger = logger or _LOG
    clock: dict[str, datetime] = {"now": now or datetime.now(UTC)}
    guard = LookaheadGuard(now=lambda: clock["now"])
    results: list[IngestResult] = []

    try:
        for spec in cfg.adapters:
            cls = registry.get(spec.name) if registry else None
            if cls is None:
                cls = _resolve_adapter_class(spec.name)
            adapter = cls()
            manifest = _manifest_for(cls, name=spec.name, manifests=manifests)
            ctx = AdapterContext(
                adapter_id=spec.name,
                run_id=run_id,
                data_dir=cfg.store_path.parent,
                logger=logger,
                secrets=secrets,
            )
            await adapter.configure(spec.config, ctx)
            mode = IngestMode.BACKFILL if spec.mode == "backfill" else IngestMode.POLL
            source: AsyncIterator[Any]
            if spec.mode == "backfill":
                window = TimeWindow(start=spec.window_start, end=spec.window_end)  # type: ignore[arg-type]
                source = adapter.backfill(window)
            else:
                source = adapter.poll()
            observations = [o async for o in source]
            validated = list(guard.validate_all(observations, manifest=manifest, mode=mode))
            receipt = store.write(validated, run_id=run_id)
            await adapter.close()
            logger.info(
                "adapter %r (%s): %d written, %d skipped",
                spec.name,
                spec.mode,
                receipt.rows_written,
                receipt.rows_skipped,
            )
            results.append(IngestResult(adapter=spec.name, mode=spec.mode, receipt=receipt))
    finally:
        if own_store:
            store.close()
    return results
