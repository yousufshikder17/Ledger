"""Validity framework (spec §7): mandatory, non-bypassable, never paywalled."""

from ledger.validity.gate import ValidityGate
from ledger.validity.multiple_testing import (
    CorrectionMethod,
    CorrectionReport,
    benjamini_hochberg,
    benjamini_yekutieli,
    bonferroni,
    correct,
    holm_bonferroni,
)
from ledger.validity.scorecard import (
    STRATUM_UPSTREAM_CONTROLS,
    BiasGuardStatus,
    DataIntegrity,
    ReproducibilityStamp,
    SampleSummary,
    TurnoverAdjusted,
    UpstreamControl,
    ValidityScorecard,
)
from ledger.validity.sharpe import (
    DeflationError,
    DeflationResult,
    deflate,
    expected_max_sharpe,
    probabilistic_sharpe_ratio,
    return_moments,
    sharpe_ratio,
)
from ledger.validity.trials import TrialRecord, TrialsLedger
from ledger.validity.walk_forward import (
    ConsistencyGrade,
    FoldResult,
    WalkForwardConsistency,
    consistency,
)

__all__ = [
    "STRATUM_UPSTREAM_CONTROLS",
    "BiasGuardStatus",
    "ConsistencyGrade",
    "CorrectionMethod",
    "CorrectionReport",
    "DataIntegrity",
    "DeflationError",
    "DeflationResult",
    "FoldResult",
    "ReproducibilityStamp",
    "SampleSummary",
    "TrialRecord",
    "TrialsLedger",
    "TurnoverAdjusted",
    "UpstreamControl",
    "ValidityGate",
    "ValidityScorecard",
    "WalkForwardConsistency",
    "benjamini_hochberg",
    "benjamini_yekutieli",
    "bonferroni",
    "consistency",
    "correct",
    "deflate",
    "expected_max_sharpe",
    "holm_bonferroni",
    "probabilistic_sharpe_ratio",
    "return_moments",
    "sharpe_ratio",
]
