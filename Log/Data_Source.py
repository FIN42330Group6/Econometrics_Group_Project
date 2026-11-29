# Data Source for Econometrics Group Project

import os
import numpy as np
import pandas as pd
import yfinance as yf

# Paths relative to the project folder (works no matter where the script is run from)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_DIR = os.path.join(ROOT, "csv")
CHART_DIR = os.path.join(ROOT, "charts")

# All files into the csv folder
os.makedirs(CSV_DIR, exist_ok = True)
# All graphs into the charts folder
os.makedirs(CHART_DIR, exist_ok = True)

tickers = ["ALB", "SPY", "HG=F", "^VIX"]
assets = ["ALB", "SPY", "HG=F"]
names = {"ALB" : "Albemarle Corp", "SPY" : "S&P 500", "HG=F" : "Copper Futures", "^VIX" : "VIX"}

# Frozen snapshot of the Yahoo download: downloaded once, then always read from disk.
# Delete this file to force a fresh download.
raw_prices = os.path.join(CSV_DIR, "raw_prices.csv")

if os.path.exists(raw_prices):
    px = pd.read_csv(raw_prices, index_col=0, parse_dates=True)
    print(f"Loaded frozen data from {raw_prices}")
else:
    px = yf.download(
        tickers,
        start = "2016-01-01",
        # "end" is exclusive so this includes Oct 31
        end="2026-11-01",
        auto_adjust=True,
        progress=False,
    )["Close"]
    px = px[tickers]               # yfinance sorts columns alphabetically; restore order
    px.to_csv(raw_prices)
    print(f"Downloaded data from Yahoo Finance and saved to {raw_prices}")

px = px.dropna() # Keep only days where all series exist

rets = 100 * np.log(px[assets] / px[assets].shift(1))   # log returns for the assets
rets["^VIX"] = px["^VIX"].diff(1)                       # VIX daily change

px = px.rename(columns = names).dropna()
rets = rets.rename(columns = names).dropna()

# Save so the whole group uses the identical dataset
px.to_csv(os.path.join(CSV_DIR, "prices.csv"))
rets.to_csv(os.path.join(CSV_DIR, "log_returns.csv"))

print(px.head())
print(px.tail())
print(rets.describe())
