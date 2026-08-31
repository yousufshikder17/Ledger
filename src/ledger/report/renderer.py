"""Markdown scorecard/report renderer (spec §7.4).

Renderers accept only ``ScoredResult`` and refuse to display anything whose
scorecard is absent or stale (hash mismatch vs the result). ``ScoredResult``
construction already verifies the binding; this module re-verifies before
rendering so a renderer can never be handed a doctored object graph. The
scorecard block is emitted unconditionally — it cannot be templated away
(spec §11: the report template *requires* the scorecard section).

Jinja2 HTML report packs (with KaTeX for the DSR formulas) land with MVP
item 9; Markdown is the reference surface.
"""

from __future__ import annotations

from ledger.backtest.result import ScoredResult, compute_result_hash

__all__ = ["render_markdown"]


def render_markdown(result: ScoredResult) -> str:
    if not isinstance(result, ScoredResult):
        raise TypeError(
            f"renderers accept only ScoredResult, got {type(result).__name__} — "
            "no result renders without its scorecard (spec §7.4)"
        )
    card = result.scorecard
    if card.result_hash != compute_result_hash(
        result.manifest, result.returns, result.positions, result.trades
    ):
        raise TypeError("stale scorecard: hash mismatch vs result (spec §7.4)")

    d = card.deflation
    wf = card.walk_forward
    t = card.turnover
    di = card.data_integrity
    rp = card.reproducibility
    guards = card.bias_guards

    lines = [
        f"# Backtest {result.manifest.strategy_id} — {result.manifest.run_id}",
        "",
        "## VALIDITY SCORECARD (mandatory — spec §7)",
        "",
        f"**Verdict:** {card.verdict}",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| Sample size | {card.sample.n_returns} returns, {card.sample.n_folds} folds, "
        f"{card.sample.n_trades or 0} trades |",
        f"| Hypotheses tested (N) | {d.n_trials} (auto-counted trials ledger) |",
        f"| Observed Sharpe (annualized, {t.label}) | {card.annualized_observed_sharpe:.2f} |",
        f"| PSR (vs SR*=0) | {d.psr:.1%} |",
        f"| Expected max Sharpe under null (N={d.n_trials}) | {d.expected_max_sharpe:.3f} |",
        f"| **Deflated Sharpe Ratio (DSR)** | **{d.dsr:.1%}** |",
        f"| Walk-forward consistency | {wf.describe()} |",
        f"| Turnover-adjusted | gross {t.gross_return:.1%}, net {t.net_return:.1%}, "
        f"turnover {t.turnover:.1f}x, net/turnover {t.net_per_turnover:.4f} |",
        "",
        f"> {d.interpretation()}",
        "",
        "### Bias guards",
        "",
        f"- PIT universe: {'PASS' if guards.pit_universe else 'FAIL'}",
        f"- Costs enabled: {'PASS' if guards.costs_enabled else 'FAIL (gross/illustrative)'}",
        f"- No full-sample statistics: {'PASS' if guards.no_full_sample_stats else 'FAIL'}",
        f"- Vintage-correct reads: {'PASS' if guards.vintage_correct else 'FAIL'}",
        f"- Walk-forward: {'IN-SAMPLE ONLY' if guards.in_sample_only else 'PASS'}",
        "",
        "### Data integrity",
        "",
        f"- Sources: {', '.join(di.sources) or '(unspecified)'}",
        f"- Ledger lookahead guard enforced at ingest: "
        f"{'yes' if di.lookahead_guard_enforced else 'no'}",
    ]
    for control in di.upstream_controls:
        lines.append(f"- Upstream ({control.provider}, {control.control}): {control.description}")
    if card.corrections:
        lines += ["", "### Multiple-testing corrections (spec §7.3)", ""]
        for c in card.corrections:
            lines.append(
                f"- {c.method.value}: m_reported={c.m_reported}, "
                f"m_effective={c.m_effective} (trials-tracked), "
                f"{c.n_significant} significant at α={c.alpha}"
            )
    lines += [
        "",
        "### Reproducibility stamp",
        "",
        f"- Manifest hash: `{rp.manifest_hash}`",
        f"- Snapshot hash: `{rp.snapshot_hash}`",
        f"- Strategy hash: `{rp.strategy_hash}`",
        f"- Universe: {rp.universe_id} · Cost model: {rp.cost_model_id} · "
        f"Seed: {rp.seed} · Code: {rp.code_version}",
    ]
    if rp.stratum_snapshot_id:
        lines.append(f"- Stratum snapshot: `{rp.stratum_snapshot_id}` (sibling-store pin)")
    lines.append("")
    return "\n".join(lines)
