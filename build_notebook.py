import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

cells.append(nbf.v4.new_markdown_cell(
"""# GARCH Volatility Forecasting & Time-Varying VaR

A direct sequel to `portfolio-var-analysis`. That project's parametric and Monte Carlo VaR both assumed **constant volatility** — one number for the whole history. Real markets don't work that way: calm stretches are followed by turbulent ones (volatility clustering), and a risk model that doesn't adapt to that will be too loose right when it matters most (during a crisis) and too tight the rest of the time.

Here we fit a **GARCH(1,1)** model — the standard tool risk desks use — to let volatility evolve day by day based on recent market behavior, then compare the resulting time-varying VaR against the flat, constant-volatility VaR from the earlier project.

Same portfolio as before (equal-weighted AAPL/MSFT/GOOGL, $1,000,000 notional), so the two projects are directly comparable."""
))

cells.append(nbf.v4.new_code_cell(
"""import numpy as np
import pandas as pd
import yfinance as yf
from scipy.stats import norm
from arch import arch_model
import matplotlib.pyplot as plt

np.random.seed(42)"""
))

cells.append(nbf.v4.new_code_cell(
"""# --- Config (same portfolio as portfolio-var-analysis) ---
tickers = ["AAPL", "MSFT", "GOOGL"]
weights = np.array([1/3, 1/3, 1/3])
portfolio_value = 1_000_000
confidence = 0.95
lookback_years = 5"""
))

cells.append(nbf.v4.new_code_cell(
"""end = pd.Timestamp.today()
start = end - pd.DateOffset(years=lookback_years)

prices = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)["Close"]
prices = prices.dropna()

returns = prices.pct_change().dropna()
portfolio_returns = returns.dot(weights)

print(f"Loaded {len(prices)} trading days for {tickers}")
portfolio_returns.tail()"""
))

cells.append(nbf.v4.new_markdown_cell("## 1. Fit a GARCH(1,1) model\n\nWe scale returns to percentage points (arch's optimizer is numerically better behaved that way), fit GARCH(1,1), and pull out the model's fitted conditional volatility for every day in the sample."))

cells.append(nbf.v4.new_code_cell(
"""returns_pct = portfolio_returns * 100  # arch expects returns in percentage points

garch = arch_model(returns_pct, vol="Garch", p=1, q=1, dist="normal")
garch_fit = garch.fit(disp="off")

print(garch_fit.summary())"""
))

cells.append(nbf.v4.new_code_cell(
"""conditional_vol_pct = garch_fit.conditional_volatility  # daily std dev, in percentage points
conditional_vol = conditional_vol_pct / 100  # back to return units

rolling_realized_vol = portfolio_returns.rolling(30).std()

fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(conditional_vol.index, conditional_vol * np.sqrt(252) * 100,
        label="GARCH(1,1) conditional volatility (annualized %)", color="#C44E52")
ax.plot(rolling_realized_vol.index, rolling_realized_vol * np.sqrt(252) * 100,
        label="30-day rolling realized volatility (annualized %)", color="#4C72B0", alpha=0.7)
ax.set_title("Volatility Clustering: GARCH Conditional Vol vs. Rolling Realized Vol")
ax.set_ylabel("Annualized volatility (%)")
ax.legend()
plt.tight_layout()
plt.savefig("volatility_clustering.png", dpi=150)
plt.show()"""
))

cells.append(nbf.v4.new_markdown_cell("## 2. Time-varying VaR vs. static VaR\n\nSame parametric VaR formula as before (`VaR = -(mu + z*sigma) * portfolio_value`), but now `sigma` is the GARCH model's day-by-day conditional volatility instead of one constant historical number."))

cells.append(nbf.v4.new_code_cell(
"""z = norm.ppf(1 - confidence)
mu = portfolio_returns.mean()
static_sigma = portfolio_returns.std()

garch_var_series = -(mu + z * conditional_vol) * portfolio_value
static_var = -(mu + z * static_sigma) * portfolio_value

print(f"Static (constant-volatility) {int(confidence*100)}% VaR: ${static_var:,.0f}")
print(f"GARCH time-varying VaR - min: ${garch_var_series.min():,.0f}, "
      f"max: ${garch_var_series.max():,.0f}, mean: ${garch_var_series.mean():,.0f}")"""
))

cells.append(nbf.v4.new_code_cell(
"""fig, ax = plt.subplots(figsize=(11, 5))
portfolio_pnl = portfolio_returns * portfolio_value
ax.plot(portfolio_pnl.index, portfolio_pnl, color="#4C72B0", alpha=0.4, linewidth=0.8, label="Daily P&L")
ax.plot(garch_var_series.index, -garch_var_series, color="#C44E52", label="GARCH time-varying VaR (loss threshold)")
ax.axhline(-static_var, color="#DD8452", linestyle="--", label="Static constant-volatility VaR")
ax.set_title(f"{int(confidence*100)}% VaR: Time-Varying (GARCH) vs. Static")
ax.set_ylabel("Daily P&L / VaR threshold ($)")
ax.legend()
plt.tight_layout()
plt.savefig("var_comparison.png", dpi=150)
plt.show()"""
))

cells.append(nbf.v4.new_markdown_cell("## 3. Backtest: which VaR model actually tracks risk better?\n\nA well-calibrated VaR should be breached about (1 - confidence) of the time overall — but a *good* risk model should also space those breaches out reasonably evenly, not let them cluster together right when a crisis hits. We check both: the overall breach rate, and whether breaches cluster in time (via how many breaches fall within 5 trading days of another breach)."))

cells.append(nbf.v4.new_code_cell(
"""static_breaches = portfolio_pnl < -static_var
garch_breaches = portfolio_pnl < -garch_var_series

expected_rate = 1 - confidence
n_days = len(portfolio_pnl)

def clustering_rate(breach_series):
    breach_days = np.where(breach_series.values)[0]
    if len(breach_days) < 2:
        return 0.0
    gaps = np.diff(breach_days)
    return float(np.mean(gaps <= 5))

summary = pd.DataFrame({
    "Static VaR": {
        "Breaches": int(static_breaches.sum()),
        "Breach rate": round(static_breaches.mean(), 4),
        "Expected rate": round(expected_rate, 4),
        "Share of breaches within 5 days of another": round(clustering_rate(static_breaches), 2),
    },
    "GARCH VaR": {
        "Breaches": int(garch_breaches.sum()),
        "Breach rate": round(garch_breaches.mean(), 4),
        "Expected rate": round(expected_rate, 4),
        "Share of breaches within 5 days of another": round(clustering_rate(garch_breaches), 2),
    },
})
summary"""
))

cells.append(nbf.v4.new_markdown_cell("## 4. Forecast: what does the model expect for tomorrow?"))

cells.append(nbf.v4.new_code_cell(
"""forecast = garch_fit.forecast(horizon=5, reindex=False)
forecast_vol_pct = np.sqrt(forecast.variance.values[-1])  # daily std dev forecast, next 5 days, in pct points
forecast_vol = forecast_vol_pct / 100

forecast_var = -(mu + z * forecast_vol) * portfolio_value

forecast_table = pd.DataFrame({
    "Day ahead": range(1, 6),
    "Forecasted daily volatility (annualized %)": (forecast_vol * np.sqrt(252) * 100).round(2),
    f"Forecasted {int(confidence*100)}% VaR ($)": forecast_var.round(0),
})
forecast_table"""
))

cells.append(nbf.v4.new_markdown_cell(
"""## Takeaway

The GARCH-based VaR reacts to recent market conditions — tightening in calm periods and widening during turbulence — while the static VaR from the original project stays fixed regardless of what's happening in the market. Both should hit their target breach rate roughly (~5% of days for a 95% VaR) over the long run, but the more informative comparison is *when* breaches happen: a constant-volatility model tends to under-react during volatile stretches, producing breaches that cluster together right when risk is actually elevated, exactly when a risk model is least useful. This is the core reason real risk desks use conditional volatility models like GARCH rather than a single historical number."""
))

nb["cells"] = cells

with open("garch_volatility_analysis.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print("Notebook written.")
