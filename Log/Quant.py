## import libraries
import os
import runpy
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
#from arch import arch_model
from statsmodels.tsa.arima.model import ARIMA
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

# All files into the csv folder
os.makedirs(CSV_DIR, exist_ok = True)
# All graphs into the charts folder
os.makedirs(CHART_DIR, exist_ok = True)
log_returns = os.path.join(CSV_DIR, "log_returns.csv")


