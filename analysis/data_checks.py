# Econometrics Group Project

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.stats.stattools import jarque_bera
from statsmodels.tsa.stattools import adfuller

# Paths relative to the project folder (works no matter where the script is run from)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_DIR = os.path.join(ROOT, "csv")
CHART_DIR = os.path.join(ROOT, "charts")

# All files into the csv folder
os.makedirs(CSV_DIR, exist_ok = True)
# All graphs into the charts folder
os.makedirs(CHART_DIR, exist_ok = True)

prices_file = os.path.join(CSV_DIR, "prices.csv")
log_returns = os.path.join(CSV_DIR, "log_returns.csv")

# Build the datasets with data_source.py if they don't exist yet
if not (os.path.exists(prices_file) and os.path.exists(log_returns)):
    import runpy
    runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_source.py"))

# Columns are already renamed (Albemarle Corp, S&P 500, Copper Futures, VIX)
px = pd.read_csv(prices_file, index_col=0, parse_dates=True)
rets = pd.read_csv(log_returns, index_col=0, parse_dates=True)

print(px.head())
print(px.tail())
print(rets.describe())

tickers = ["ALB", "SPY", "HG=F", "^VIX"]
assets = ["ALB", "SPY", "HG=F"]
names = {"ALB" : "Albemarle Corp", "SPY" : "S&P 500", "HG=F" : "Copper Futures", "^VIX" : "VIX"}


# One colour per series, used in every chart
colors = {"Albemarle Corp": "tab:blue", "S&P 500": "tab:orange",
          "Copper Futures": "tab:green", "VIX": "tab:red"}

# Price over time graph
for col in px.columns:           # one png per series
    plt.figure(figsize=(11,7))
    plt.plot(px.index, px[col], color=colors[col], linewidth=0.8)
    plt.title(f"{col} price over time")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.tight_layout()
    plt.savefig(f"{CHART_DIR}/{col} price over time")
    plt.show()

# Returns over time graph 
plt.figure(figsize=(11,7))
for col in rets.columns:
    plt.plot(rets.index, rets[col], label=col, color=colors[col], linewidth=0.8)
plt.xlabel('Date')
plt.title('Returns over time')
plt.legend()
plt.tight_layout()
plt.savefig(f"{CHART_DIR}/Returns over time")
plt.show()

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
plt.savefig(f"{CHART_DIR}/Correlation Heatmap")
plt.show()


# Histograms of the log returns 
for asset in ["Albemarle Corp", "S&P 500", "Copper Futures"]:
    plt.figure()
    plt.hist(rets[asset], bins=60, label=asset, color=colors[asset])
    plt.legend()
    plt.xlabel("Returns (%)")
    plt.savefig(f"{CHART_DIR}/{asset} Distribution")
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
adf_summary = []                  # (asset, series, p-value, verdict) for the final summary
for asset in names.values():
    for label, series, reg in [("price", px[asset], "c" if asset == "VIX" else "ct"),
                               ("return", rets[asset], "c")]:
        result = adfuller(series, regression=reg, autolag="AIC")
        print(f"\n{asset} {label} Stationarity")
        print("ADF Statistic: %f" % result[0])
        print("p-value: %f" % result[1])
        print("Critical Values:")
        for key, value in result[4].items():
            print("\t%s: %.3f" % (key, value))
        # ADF H0: the series has a unit root (non-stationary)
        if result[1] < 0.05:
            verdict = "stationary"
            print("Reject H0: the series is stationary")
        else:
            verdict = "NOT stationary"
            print("Fail to reject H0: the series is not stationary (unit root)")
        adf_summary.append((asset, label, result[1], verdict))

# Summary of the ADF results (5% level)
print("\nADF stationarity summary (5% level)")
for asset, label, pvalue, verdict in adf_summary:
    print(f"{asset:<15} {label:<7} p-value = {pvalue:.4f}  ->  {verdict}")
