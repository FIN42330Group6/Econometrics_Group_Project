# Data for Econometrics Group Project

import os
import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.stats.stattools import jarque_bera
from statsmodels.tsa.stattools import adfuller

# All files into the csv folder
os.makedirs("csv", exist_ok = True)
# All graphs into the charts folder
os.makedirs("charts", exist_ok = True)

tickers = ["ALB", "SPY", "HG=F", "^VIX"]

# Frozen snapshot of the Yahoo download: downloaded once, then always read from disk.
# Delete this file to force a fresh download.
raw_prices = "csv/raw_prices.csv"

if os.path.exists(raw_prices):   # Using this command to read raw_prices doc instead downlading from yf
    px = pd.read_csv(raw_prices, index_col=0, parse_dates=True) 
    print(f"Loaded frozen data from {raw_prices}")
else:
    px = yf.download(
        tickers,
        start="2016-01-01",
        # 'end' is exclusive, so this includes Oct 31
        end="2026-11-01",
        auto_adjust=True,
        progress=False,
    )["Close"]
    px = px[tickers]           # yfinance sorts columns alphabetically; restore order
    px.to_csv(raw_prices)
    print(f"Downloaded data from Yahoo Finance and saved to {raw_prices}")

px = px.dropna()                 # keep only days where all series exist

assets = ["ALB", "SPY", "HG=F"]

rets = 100 * np.log(px[assets] / px[assets].shift(1))   # log returns for the assets
rets["VIX"] = px["^VIX"].diff(1)                                 # VIX daily change

names = {"ALB" : "Albemarle Corp", "SPY" : "S&P 500", "HG=F" : "Copper Futures", "^VIX" : "VIX"}
px = px.rename(columns = names).dropna() 
rets = rets.rename(columns = names).dropna()

# One colour per series, used in every chart
colors = {"Albemarle Corp": "tab:blue", "S&P 500": "tab:orange",
          "Copper Futures": "tab:green", "VIX": "tab:red"}

print(px.head())
print(px.tail())
print(rets.describe())

# Price over time graph
for col in px.columns:           # one png per series
    plt.figure(figsize=(11,7))
    plt.plot(px.index, px[col], color=colors[col], linewidth=0.8)
    plt.title(f"{col} price over time")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.tight_layout()
    plt.savefig(f"charts/{col} price over time")
    plt.show()

# Returns over time graph 
plt.figure(figsize=(11,7))
for col in rets.columns:
    plt.plot(rets.index, rets[col], label=col, color=colors[col], linewidth=0.8)
plt.xlabel('Date')
plt.title('Returns over time')
plt.legend()
plt.tight_layout()
plt.savefig("charts/Returns over time")
plt.show()

# Save so the whole group uses the identical dataset
px.to_csv("csv/prices.csv")
rets.to_csv("csv/log_returns.csv")

corr = rets.corr()                # Calculating the correlation among the assets

fig, ax = plt.subplots(figsize=(5.5, 4.5)) # Correlation Heatmap
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr)), corr.columns)
ax.set_yticks(range(len(corr)), corr.index)
for i in range(len(corr)):
    for j in range(len(corr)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center")
fig.colorbar(im)
ax.set_title("Correlation of daily returns")
plt.savefig("charts/Correlation Heatmap")
plt.show()


# Histograms of the log returns 
for asset in ["Albemarle Corp", "S&P 500", "Copper Futures"]:
    plt.figure()
    plt.hist(rets[asset], bins=50, label=asset, color=colors[asset])
    plt.legend()
    plt.xlabel("Returns (%)")
    plt.savefig(f"charts/{asset} Distribution")
    plt.show()

# Jarque-Bera Statistic (JB stat, p-value, skewness, kurtosis)
for asset in ["Albemarle Corp", "S&P 500", "Copper Futures"]:
    jb_stat, jb_pvalue, skewness, kurtosis = jarque_bera(rets[asset])
    print(f"\nJarque-Bera test: {asset}")
    print(f"Jarque-Bera statistic: {jb_stat:.4f}")
    print(f"p-value: {jb_pvalue:.4f}")
    print(f"Skewness: {skewness:.4f}")
    print(f"Kurtosis: {kurtosis:.4f}")
    if jb_pvalue < 0.05:
        print("Reject H0: returns are not normally distributed")
    else:
        print("Fail to reject H0: no evidence against normality")

# Assets Stationarity, both for prices and returns
print("\nAssets Stationarity")
for asset in names.values():
    for label, series, reg in [("price", px[asset], "ct"),
                               ("return", rets[asset], "c")]:
        result = adfuller(series, regression=reg, autolag="AIC")
        print(f"\n{asset} {label} Stationarity")
        print("ADF Statistic: %f" % result[0])
        print("p-value: %f" % result[1])
        print("Critical Values:")
        for key, value in result[4].items():
            print("\t%s: %.3f" % (key, value))
