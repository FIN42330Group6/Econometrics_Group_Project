## import libraries
import os
import runpy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from arch import arch_model
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.stattools import jarque_bera, durbin_watson
from statsmodels.stats.diagnostic import (
    acorr_ljungbox,
    acorr_breusch_godfrey,
    het_arch,
    het_breuschpagan,
    het_white,
    linear_reset)
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from scipy.stats import skew, kurtosis

# Paths relative to the project folder (works no matter where the script is run from)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_DIR = os.path.join(ROOT, "csv")
CHART_DIR = os.path.join(ROOT, "charts")

os.makedirs(CSV_DIR, exist_ok = True) # All files into the csv folder
os.makedirs(CHART_DIR, exist_ok = True) # All graphs into the charts folder
log_returns = os.path.join(CSV_DIR, "log_returns.csv")

prices_file = os.path.join(CSV_DIR, "prices.csv")
log_returns = os.path.join(CSV_DIR, "log_returns.csv")

if not (os.path.exists(prices_file) and os.path.exists(log_returns)):
    runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "Data_Source.py"), run_name = "__main__")

rets = pd.read_csv(log_returns, index_col=0, parse_dates=True).sort_index() #import log returns dataset


## Define model variables
TARGET = "Albemarle Corp" #dependent variable
REGRESSORS = ["S&P 500", "Copper Futures", "VIX"] #explanatory variables
VARIABLES = ["SPY_Lag", "Copper_Lag", "VIX_Lag"] #lagged explanatory variables

def prepare_data(rets, horizon):
    data = rets[[TARGET]+REGRESSORS].copy().sort_index()
    if data.index.has_dupicates:
        raise ValueError("Duplicate dates found.")
    if not np.isfinite(data.to_numpy()).all():
        raise ValueError("Missing or infinite observations found.")
    data[VARIABLES] = data[REGRESSORS].shift(horizon)
    return data.dropna()

## estimation and evaluation samples 
def split_data(data, evaluation_window = 250, initial_window = 750, horizon = 1):
    split = len(data) - evaluation_window
    end = split - horizon +1
    if end < initial_window:
        raise ValueError("Insufficient historical observations.")
    train = data.iloc[end - initial_window:end]
    test = data.iloc[split:]
    return train, test

## residual diagnostics
def residual_diagnostics(residuals):
    residuals = pd.Series(residuals).dropna()
    lb = acorr_ljungbox(residuals, lags=[10], return_df=True)
    arch_test = het_arch(residuals, n_lags=10)
    jb, jb_p, _, _ = jarque_bera(residuals)
    return pd.DataFrame({
        "Statistic": [lb["lb_stat"].iloc[0], arch_test[0], jb],
        "p-value": [lb["lb_pvalue"].iloc[0], arch_test[1], jb_p]
},index=["Ljung-Box", "ARCH", "Jarque-Bera"])

## OLS model
def fit_ols(train):
    X = sm.add_constant(train[REGRESSORS], has_constant = "add")
    y = train[TARGET]
    model = sm.OLS(y, X).fit()
    return sm.OLS(y, X).fit()

### ARIMA model
def fit_arima(train, order):
    return ARIMA(train[TARGET].to_numpy(), order=order).fit()

def select_arima(train):
    #ADF test; H_0; the series has a unit root (non-stationary)
    adf = adfuller(train[TARGET], autolag = "AIC")
    print("\nADF statistic:", adf[0])
    print("ADF p-value:", adf[1])
    if adf[1] >= 0.05:
        raise ValueError("Review stationarity before using d=0.")
    orders = [(0,0,0,), (1,0,0), (0,0,1), (1,0,1)]
    results = []
    for order in orders:
        model = fit_arima(train, order)
        if (model.mle_retravles.get("converged", False) and np.isfinite(model.bic)):
            results.append({"Order": order, "AIC": model.aic, "BIC": model.bic})
    if not results:
        raise ValueError("No ARIMA models converged.")
    comparison = pd.DataFrame(results).sort_values(by="BIC")
    best_order = comparison.iloc[0]["Order"]
    return best_order, comparison

## GARCH model
GARCH_MODELS = { "ARCH(1)": (1,0,'normal'), "GARCH(1,1)": (1,1,'normal'), "GARCH(1,1) Student-t": (1,1,'t')}

def fit_garch(train, name, scale = 100):
    p, q, dist = GARCH_MODELS[name]
    return arch_model(train[TARGET]*scale, mean = "Constant", vol='Garch', p=p, q=q, dist=dist, rescale = False).fit(disp="off")
