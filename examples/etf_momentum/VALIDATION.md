# ETF momentum validation

Validated locally on 2026-08-31 using Yahoo Finance observations stored in an
immutable Ledger snapshot.

- Coverage: 2013-01-02 through 2026-08-28
- Inputs: SPY, QQQ, IWM, EFA, EEM
- Observations: 17,175 daily bars and 219 corporate actions
- Evaluation: 2015-01-31 through 2026-07-31, monthly, $1,000,000 starting NAV
- Outputs: 138 returns, 276 positions, 344 trades, 8 walk-forward folds
- Net return: -7.3%
- Annualized Sharpe: -0.06
- Deflated Sharpe Ratio: 42.3%
- Walk-forward consistency: weak; positive in 3 of 8 folds
- Estimated ten-percent-ADV capacity: $145.4 million

Snapshot hash:
`7a8c78f0174116f0a837f424580cde2952500476d523bc78d6eb5674aa76a455`.

The negative result is retained deliberately: this workflow validates that
Ledger runs honestly over real multi-year data; it does not claim the strategy
has investment merit. Yahoo data can be revised upstream, so future downloads
may produce a different snapshot hash.
