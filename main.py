#!/usr/bin/env python3
#!/usr/bin/env python3
"""
Multi-Factor Equity Portfolio Analysis 

What this script does:

1. Downloads historical stock prices for a defined universe of stocks.
2. Downloads Fama-French 5-factor data (Mkt-RF, SMB, HML, RMW, CMA) plus risk-free rate.
3. Converts daily prices into monthly returns and aligns them with factor data.
4. Calculates "excess returns" for each stock (returns minus risk-free rate).
5. Performs rolling regressions of each stock’s excess returns on the Fama-French factors 
   to estimate monthly alpha (the stock’s expected return unexplained by common risk factors).
6. Uses the alpha as a signal to construct a **long-only portfolio**:
   - Only positive alpha stocks are invested in.
   - Each position is capped (e.g., max 2% per stock).
   - Weights are normalized to sum to 1.
7. Performs an **out-of-sample monthly backtest**:
   - Portfolio weights are decided at the end of month t and applied to month t+1 returns.
   - Computes portfolio returns over time.
8. Calculates key metrics for performance analysis:
   - Annualized return, volatility, Sharpe ratio, maximum drawdown.
   - CAPM alpha and beta relative to a benchmark (SPY).
9. Displays top holdings from the most recent rebalance.
10. Saves key outputs to CSV files for inspection:
    - `weights_shifted.csv` : portfolio weights applied each month
    - `portfolio_returns.csv` : portfolio monthly returns
    - `ff_aligned.csv` : Fama-French factors aligned to portfolio returns

Purpose:

- Helps identify stocks that outperform based on factor exposures.
- Provides a systematic, rules-based long-only strategy.
- Measures risk-adjusted performance and sensitivity to the market (beta).
- Useful for portfolio research, backtesting, and factor investing analysis.

Notes:

- Handles missing data and aligns dates between stock returns and factor data.
- Rolling window size and weight caps are configurable.
"""


import warnings
import numpy as np
import pandas as pd
import yfinance as yf
from pandas_datareader import data as pdr
import statsmodels.api as sm

warnings.filterwarnings("ignore")

# CONFIG
UNIVERSE = [
    "AAPL","MSFT","AMZN","GOOG","META","NVDA","JPM","XOM","JNJ","PG",
    "BRK-B","PEP","AVGO","COST","ORCL","V","HD","KO","ABBV","ADBE"
]
START, END = "2012-01-01", "2025-01-01"
LOOKBACK_MONTHS = 36
WEIGHT_CAP = 0.02
RISK_FREE_COL = "RF"

# DATA HELPERS
def load_prices(tickers, start, end):
    print("Downloading price data...")
    px = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)["Close"]
    if isinstance(px.columns, pd.MultiIndex):
        px = px.droplevel(0, axis=1)
    px = px.sort_index().dropna(how="all")
    print(f"Prices: {px.shape}")
    return px

def to_monthly_returns(px):
    mret = px.resample("M").last().pct_change().dropna(how="all")
    mret.index = mret.index.to_period("M").to_timestamp("M")
    return mret

def load_ff_factors():
    print("Downloading Fama-French factors...")
    ff_raw = pdr.DataReader("F-F_Research_Data_5_Factors_2x3", "famafrench")
    ff = ff_raw[0] if isinstance(ff_raw, dict) else ff_raw
    ff.index = ff.index.to_timestamp("M")
    ff = ff / 100.0
    ff = ff.dropna(how="any")
    print(f"Fama-French factors: {ff.shape}")
    return ff

# LOAD DATA
prices = load_prices(UNIVERSE, START, END)
mret = to_monthly_returns(prices)
ff = load_ff_factors()

# ALIGN DATA
common_index = mret.index.intersection(ff.index)
if common_index.empty:
    raise SystemExit("No overlapping dates between prices and FF factors.")
mret = mret.loc[common_index]
ff = ff.loc[common_index]
excess = mret.subtract(ff[RISK_FREE_COL], axis=0)

# ROLLING ALPHA
def rolling_alpha(y, ff_df, window=36):
    cols = ["Mkt-RF","SMB","HML","RMW","CMA"]
    alphas, dates = [], []
    for t in range(window, len(y)):
        ys = y.iloc[t-window:t]
        Xs = ff_df[cols].iloc[t-window:t]
        valid = ys.index.intersection(Xs.index)
        ys, Xs = ys.loc[valid], Xs.loc[valid]
        if len(ys) < window // 2:
            alphas.append(np.nan)
            dates.append(y.index[t])
            continue
        Xc = sm.add_constant(Xs)
        try:
            alpha_m = sm.OLS(ys.values, Xc.values).fit().params[0]
        except Exception:
            alpha_m = np.nan
        alpha_a = (1+alpha_m)**12 -1 if pd.notna(alpha_m) else np.nan
        alphas.append(alpha_a)
        dates.append(y.index[t])
    return pd.Series(alphas, index=dates).dropna()

def compute_all_alphas(excess_df, ff_df, window=36):
    out = {}
    for c in excess_df.columns:
        s = excess_df[c].dropna()
        if len(s) >= window+1:
            out[c] = rolling_alpha(s, ff_df, window)
    return pd.DataFrame(out).dropna(how="all")

alphas = compute_all_alphas(excess, ff)
if alphas.empty:
    raise SystemExit("No alpha signals computed.")

# PORTFOLIO CONSTRUCTION
def build_weights(alpha_row, cap=WEIGHT_CAP):
    pos = alpha_row[alpha_row>0].dropna()
    if pos.empty:
        return pd.Series(0.0, index=alpha_row.index)
    w = pos/pos.sum()
    w = (w.clip(upper=cap))/w.clip(upper=cap).sum()
    full = pd.Series(0.0, index=alpha_row.index)
    full.update(w)
    return full

weights = {dt: build_weights(alphas.loc[dt].reindex(mret.columns).fillna(0)) for dt in alphas.index}
W = pd.DataFrame(weights).T.reindex(columns=mret.columns).fillna(0)

# BACKTEST
W_shift = W.shift(1).reindex(mret.index).fillna(0)
port_ret = (W_shift*mret).sum(axis=1).dropna()

# METRICS
def ann_return(r): return (1+r).prod()**(12/len(r))-1
def ann_vol(r): return r.std()*np.sqrt(12)
def sharpe(r): return r.mean()/r.std()*np.sqrt(12) if r.std()!=0 else np.nan
def max_dd(r): return ((1+r).cumprod()/((1+r).cumprod().cummax())-1).min()

bench_px = yf.download("SPY", start=START, end=END, auto_adjust=True, progress=False)["Close"]
bench_mret = bench_px.resample("M").last().pct_change().reindex(port_ret.index).dropna()
port_ret = port_ret.loc[bench_mret.index]

R,V,S,DD = ann_return(port_ret), ann_vol(port_ret), sharpe(port_ret), max_dd(port_ret)

# CAPM alpha/beta (only if data exists)
rf_series = ff.loc[port_ret.index, RISK_FREE_COL]
capm_df = pd.concat([port_ret, bench_mret, rf_series], axis=1).dropna()
if len(capm_df)>=2:
    ex_port = capm_df.iloc[:,0]-capm_df.iloc[:,2]
    ex_bench = capm_df.iloc[:,1]-capm_df.iloc[:,2]
    X = sm.add_constant(ex_bench.values)
    Y = ex_port.values
    capm = sm.OLS(Y,X).fit()
    alpha_ann = (1+capm.params[0])**12-1
    beta = capm.params[1]
else:
    alpha_ann = np.nan
    beta = np.nan

# OUTPUT
print("\n--- Backtest Summary ---")
print(f"Period: {port_ret.index.min().date()} to {port_ret.index.max().date()}")
print(f"Ann. Return: {R:.2%}\nAnn. Vol: {V:.2%}\nSharpe: {S:.2f}\nMax DD: {DD:.2%}")
print(f"CAPM Alpha (ann): {alpha_ann:.2%}\nBeta: {beta:.2f}")
print("\nTop holdings:")
print(W_shift.iloc[-1].sort_values(ascending=False).head(10))

# SAVE CSV
W_shift.to_csv("weights_shifted.csv")
port_ret.to_csv("portfolio_returns.csv")
ff.loc[port_ret.index].to_csv("ff_aligned.csv")
print("\nSaved weights_shifted.csv, portfolio_returns.csv, ff_aligned.csv")
