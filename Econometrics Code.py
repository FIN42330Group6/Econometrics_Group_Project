# Data for Econometrics Group Project
import yfinance as yf
import numpy as np
import pandas as pd

tickers = ["ALB", "SPY", "HG=F", "^VIX"]

px = yf.download(
    tickers,
    start="2016-01-01",
    # 'end' is exclusive, so this includes Oct 31
    end="2026-11-01",
    auto_adjust=True,
    progress=False,
)["Close"]

px = px[tickers]                 # yfinance sorts columns alphabetically; restore order
px = px.dropna()                 # keep only days where all series exist

assets = ["ALB", "SPY", "HG=F"]

rets = 100 * np.log(px[assets] / px[assets].shift(1))   # log returns for the assets
rets["VIX"] = px["^VIX"]                                 # VIX as a level
# or, for the daily change instead of the level:
# rets["dVIX"] = px["^VIX"].diff()

rets = rets.dropna()

print(px.tail())
print(rets.describe())

# Save so the whole group uses the identical dataset
px.to_csv("prices.csv")
rets.to_csv("log_returns.csv")

print("Hello World")

