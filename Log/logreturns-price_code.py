# Data for Econometrics Group Project

import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.stats.stattools import jarque_bera

tickers = ["ALB", "SPY", "HG=F", "^VIX"]

px = yf.download(
    tickers,
    start="2016-01-01",
    # 'end' is exclusive, so this includes Oct 31
    end="2026-11-01",
    auto_adjust=True,
    progress=False,
)["Close"]

px = px[tickers]               # yfinance sorts columns alphabetically; restore order
px = px.dropna()                 # keep only days where all series exist

assets = ["ALB", "SPY", "HG=F"]

rets = 100 * np.log(px[assets] / px[assets].shift(1))   # log returns for the assets
rets["VIX"] = px["^VIX"]                                 # VIX as a level
# or, for the daily change instead of the level:
# rets["dVIX"] = px["^VIX"].diff()

names = {"ALB" : "Albemarle Corp", "SPY" : "S&P 500", "HG=F" : "Copper Futures"}
rets = rets.rename(columns = names).dropna()

print(px.head())
print(px.tail())
print(rets.describe())

# Save so the whole group uses the identical dataset
px.to_csv("prices.csv")
rets.to_csv("log_returns.csv")

print(rets.corr())                # Calculating the correlation among the assets

# Histogram for Albemarle Corp
plt.hist(rets["Albemarle Corp"], label = "Albemarle Corp", color = "green")
plt.legend()
plt.xlabel("Returns")
plt.savefig("Albemarle Corp Distribution")
plt.show()

# Histogram for S&P500
plt.hist(rets["S&P 500"], label = "S&P 500", color= "lightblue")
plt.legend()
plt.xlabel("Returns")
plt.savefig("S&P 500 Distribution")
plt.show()

# Jarque-Bera Statistic (JB stat, p-value, skewness, kurtosis)
for asset in ["Albemarle Corp", "S&P 500", "Copper Futures"]:
    jb_stat, jb_pvalue, skewness, kurtosis = jarque_bera(rets[asset])
    print(f"\nJarque-Bera test: {asset}")
    print(f"Jarque-Bera statistic: {jb_stat:.4f}")
    print(f"p-value: {jb_pvalue:.4f}")
    print(f"Skewness: {skewness:.4f}")
    print(f"Kurtosis: {kurtosis:.4f}")

