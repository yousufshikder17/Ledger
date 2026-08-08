"""Dataset snapshots (spec §2.3, §4.8).

A snapshot is a content-addressed, immutable materialization of the store at
a fixed ``as_of``: Parquet partitions plus a manifest of the source vintages
used. Local->cloud handoff pushes a snapshot; backtests reference snapshots
by hash. The push plumbing ships in MVP; the managed service does not
(spec §10).
"""

from __future__ import annotations

from pathlib import Path

from ledger.schema.times import AsOf
from ledger.store.interface import DataStore, SnapshotRef

__all__ = ["create_snapshot", "push_snapshot"]


def create_snapshot(store: DataStore, *, as_of: AsOf, target_dir: Path) -> SnapshotRef:
    """Materialize + hash. Delegates to the store (spec §4.8)."""
    return store.snapshot(as_of=as_of, target_dir=target_dir)


def push_snapshot(ref: SnapshotRef, *, endpoint: str) -> None:
    """MVP plumbing: upload a snapshot to a shared/cloud endpoint by content
    hash. Ingestion may touch the network; research never does (spec §2.4)."""
    raise NotImplementedError("post-MVP: snapshot push (spec §12 R4-R5)")
