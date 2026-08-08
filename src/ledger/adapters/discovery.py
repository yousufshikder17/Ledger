"""Entry-point plugin discovery (spec §3.1, MVP item 10).

Adapters register under the ``ledger.adapters`` entry-point group; factor and
strategy packs under ``ledger.factors`` / ``ledger.strategies``. Any
pip-installable package can ship a plugin. Manifests are loadable without
importing adapter code, so ``ledger adapters list`` is side-effect free.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources
from importlib.metadata import EntryPoint, entry_points
from pathlib import Path

from ledger.adapters.manifest import AdapterManifest, ManifestError, load_manifest

__all__ = ["ADAPTER_GROUP", "DiscoveredAdapter", "discover_adapters", "load_adapter_manifest"]

ADAPTER_GROUP = "ledger.adapters"
FACTOR_GROUP = "ledger.factors"
STRATEGY_GROUP = "ledger.strategies"


@dataclass(frozen=True, kw_only=True, slots=True)
class DiscoveredAdapter:
    name: str
    entry_point: EntryPoint

    def load(self) -> type:
        """Import and return the adapter class (deferred until needed)."""
        return self.entry_point.load()  # type: ignore[no-any-return]


def discover_adapters() -> list[DiscoveredAdapter]:
    return [
        DiscoveredAdapter(name=ep.name, entry_point=ep) for ep in entry_points(group=ADAPTER_GROUP)
    ]


def load_adapter_manifest(package: str) -> AdapterManifest:
    """Load ``manifest.toml`` shipped inside an adapter package — without
    importing the adapter's code (spec §3.1)."""
    try:
        root = resources.files(package)
    except ModuleNotFoundError as exc:
        raise ManifestError(f"adapter package {package!r} is not installed") from exc
    with resources.as_file(root / "manifest.toml") as path:
        return load_manifest(Path(path))
