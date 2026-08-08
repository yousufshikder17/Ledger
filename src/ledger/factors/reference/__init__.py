"""Ledger's reference factor library (spec §10 MVP item 6).

Registered under the ``ledger.factors`` entry-point group; ``FACTOR_DIR``
points at the packaged declarative YAML definitions. Each library factor
ships with a factsheet + validity scorecard computed in CI on a reference
universe (spec §5.3) — a collapsing scorecard is labeled, not hidden.
"""

from pathlib import Path

FACTOR_DIR = Path(__file__).parent

__all__ = ["FACTOR_DIR"]
