"""Ledger's reference strategy library (spec §5.2).

Registered under the ``ledger.strategies`` entry-point group; ``STRATEGY_DIR``
points at the packaged declarative YAML definitions.
"""

from pathlib import Path

STRATEGY_DIR = Path(__file__).parent

__all__ = ["STRATEGY_DIR"]
