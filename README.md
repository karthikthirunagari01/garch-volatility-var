# GARCH Volatility Forecasting & Time-Varying VaR

A direct sequel to [`portfolio-var-analysis`](https://github.com/karthikthirunagari01/portfolio-var-analysis). That project's parametric and Monte Carlo VaR both assumed **constant volatility** — one flat number for the whole history. Real markets exhibit volatility clustering: calm stretches followed by turbulent ones. Here we fit a **GARCH(1,1)** model — the standard tool risk desks use — to let volatility evolve day by day, and compare the resulting time-varying VaR against the static VaR from the earlier project.

Same portfolio as before (equal-weighted AAPL/MSFT/GOOGL, $1,000,000 notional), so the two projects are directly comparable.

## What's in the notebook

1. **Fit GARCH(1,1)** on portfolio daily returns using the `arch` package.
2. **Volatility clustering plot**: GARCH conditional volatility vs. a 30-day rolling realized volatility — both track the same turbulent stretches, including a sharp spike to ~58% annualized volatility in one period.
3. **Time-varying VaR vs. static VaR**: same parametric VaR formula, but `sigma` now comes from the GARCH model day by day instead of one constant historical number.
4. **Backtest**: compares not just the overall breach rate (both models hit close to the target ~5%) but whether breaches *cluster in time* — the more important test for a risk model, since clustered breaches mean the model was blind exactly when risk was highest.
5. **5-day-ahead forecast**: what GARCH expects for volatility and VaR tomorrow through the next few days.

## Results (from the included run)

| | Static VaR | GARCH VaR |
|---|---|---|
| Breach rate | 5.02% | 5.34% |
| Expected rate | 5.00% | 5.00% |
| Share of breaches within 5 days of another | **44%** | **29%** |

Both models hit roughly their target breach rate on average — but the static model's breaches clustered together far more (44% of breaches occurred within 5 days of another breach, vs. 29% for GARCH). That's the core argument for using a time-varying volatility model: it's not that constant-volatility VaR is "wrong" on average, it's that it fails to adapt exactly when markets get turbulent, which is when a risk model matters most. The GARCH-based VaR ranged from ~$13,700 in calm periods to ~$59,800 during the volatility spike, versus a single fixed ~$24,400 for the static model.

## Files

- `garch_volatility_analysis.ipynb` — the full analysis, executed with outputs and saved plots
- `build_notebook.py` — generator script (change the portfolio, confidence level, or GARCH order here and rerun)
- `volatility_clustering.png`, `var_comparison.png` — saved plots

## Requirements

```
pip install pandas numpy matplotlib scipy yfinance arch
```
