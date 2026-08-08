"""The trials ledger (spec §5.4, §7.2) — auto-counted N.

Deflation depends on the number of strategy configurations tried. An honest
user cannot be trusted to remember, and a dishonest one cannot be trusted to
report, so N is *counted* by the platform: every scored run registers its
strategy hash here, and the validity gate reads N (and the variance of trial
Sharpes) from this ledger, never from an argument a caller could shade.

Persistence is an append-only JSONL file per project; re-running the exact
same strategy hash updates that trial rather than inflating N.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

__all__ = ["TrialRecord", "TrialsLedger"]


@dataclass(frozen=True, kw_only=True, slots=True)
class TrialRecord:
    strategy_hash: str
    #: Per-period observed Sharpe of the trial (units of spec §7.2 math).
    observed_sharpe: float
    recorded_at: str  # ISO-8601 UTC


class TrialsLedger:
    """Counts distinct strategy variants tried within a project/session.

    ``path=None`` keeps the ledger in memory (tests, throwaway sessions);
    with a path, every record is appended to JSONL so N survives restarts —
    deleting the file to reset N is exactly the kind of act the scorecard's
    reproducibility stamp makes visible (the manifest embeds N).
    """

    def __init__(self, path: Path | None = None) -> None:
        self._path = path
        self._trials: dict[str, TrialRecord] = {}
        if path is not None and path.exists():
            for line in path.read_text().splitlines():
                if not line.strip():
                    continue
                data = json.loads(line)
                record = TrialRecord(
                    strategy_hash=data["strategy_hash"],
                    observed_sharpe=float(data["observed_sharpe"]),
                    recorded_at=data["recorded_at"],
                )
                self._trials[record.strategy_hash] = record

    def record(self, *, strategy_hash: str, observed_sharpe: float) -> TrialRecord:
        """Register a trial. Distinct hashes increment N; re-running the same
        hash refreshes its Sharpe without inflating the count."""
        record = TrialRecord(
            strategy_hash=strategy_hash,
            observed_sharpe=observed_sharpe,
            recorded_at=datetime.now(UTC).isoformat(),
        )
        self._trials[strategy_hash] = record
        if self._path is not None:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        {
                            "strategy_hash": record.strategy_hash,
                            "observed_sharpe": record.observed_sharpe,
                            "recorded_at": record.recorded_at,
                        }
                    )
                    + "\n"
                )
        return record

    @property
    def count(self) -> int:
        """N — the denominator of honesty (spec §7.1)."""
        return len(self._trials)

    def sharpes(self) -> list[float]:
        return [t.observed_sharpe for t in self._trials.values()]

    def sharpe_variance(self) -> float:
        """Var[{SR̂ᵢ}] across distinct trials (ddof=1); 0.0 below 2 trials."""
        sharpes = self.sharpes()
        if len(sharpes) < 2:
            return 0.0
        mean = sum(sharpes) / len(sharpes)
        return sum((s - mean) ** 2 for s in sharpes) / (len(sharpes) - 1)
