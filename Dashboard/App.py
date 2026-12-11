"""
App.py: the Streamlit front end of our Forecasting Horserace.

How to run (from the repo root):
    pip install -r requirements.txt
    streamlit run App.py

This file only builds the interface. The models and the scoring live in
src/ so that App.py and reproduce.py import the same code and print the
same numbers (assignment Section 6.2).

SKELETON: every section below maps to a requirement in Group_Assignment.pdf
(Sections 2.3-2.5 and 9.1). Sections marked TODO show a blue placeholder
box in the app listing what still has to be built there.
"""

# --------------------------------------------------------------------------
# 0. Package check: fail with a clear message instead of a traceback
# --------------------------------------------------------------------------
import importlib.util
import sys
from pathlib import Path

# import name -> name on PyPI (they differ for some packages)
REQUIRED_PACKAGES = {
    "streamlit": "streamlit",      # the web app framework
    "numpy": "numpy",
    "pandas": "pandas",
    "scipy": "scipy",              # normal distribution for the DM p-value
    "statsmodels": "statsmodels",  # OLS and ARIMA, ADF test, diagnostics
    "arch": "arch",                # GARCH models
    "yfinance": "yfinance",        # data download
    "plotly": "plotly",            # interactive charts in the app
}

missing = [pip_name for module, pip_name in REQUIRED_PACKAGES.items()
           if importlib.util.find_spec(module) is None]
if missing:
    sys.exit(
        "Missing packages: " + ", ".join(missing) + "\n"
        "Install everything with:  pip install -r requirements.txt"
    )

# --------------------------------------------------------------------------
# 1. Imports
# --------------------------------------------------------------------------
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402,F401  (TODO: charts)
import statsmodels.api as sm  # noqa: E402,F401  (TODO: OLS)
import streamlit as st  # noqa: E402
import yfinance as yf  # noqa: E402,F401  (TODO: optional live download)
from arch import arch_model  # noqa: E402,F401  (TODO: GARCH)
from statsmodels.tsa.arima.model import ARIMA  # noqa: E402,F401  (TODO: ARIMA)

# Our own modules in src/ (same import path as tests/ and reproduce.py)
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import evaluation as ev  # noqa: E402,F401
# TODO: import models as md   (src/models.py, not written yet)

# --------------------------------------------------------------------------
# 2. Settings shared by the whole app
# --------------------------------------------------------------------------
DATA_DIR = ROOT / "csv"
TARGET = "Albemarle Corp"                            # series we forecast
REGRESSORS = ["S&P 500", "Copper Futures", "VIX"]    # OLS explanatory variables (lagged!)

MIN_EVAL = 250          # brief 2.1: at least 250 daily out-of-sample forecasts
MIN_ESTIMATION = 500    # smallest estimation window we allow (~2 years of trading days)
HORIZONS = [1, 5]       # brief 2.3: h = 1 mandatory, h = 5 extra credit


def todo(title, items):
    """Placeholder box for a section that still has to be built."""
    st.info(f"**TODO: {title}**\n\n" + "\n".join(f"- {item}" for item in items))


# --------------------------------------------------------------------------
# 3. Data (brief 2.1): frozen CSVs built by Log/Data_Source.py
# --------------------------------------------------------------------------
@st.cache_data
def load_data():
    """Prices and returns (log returns in % per day; VIX in daily changes)."""
    prices = pd.read_csv(DATA_DIR / "prices.csv", index_col=0, parse_dates=True)
    returns = pd.read_csv(DATA_DIR / "log_returns.csv", index_col=0, parse_dates=True)
    return prices, returns


st.set_page_config(page_title="The Forecasting Horserace", layout="wide")
st.title("The Forecasting Horserace")
st.caption(f"Forecasting {TARGET} daily returns: OLS vs ARIMA vs GARCH "
           "against a naive benchmark, out of sample.")

try:
    prices, returns = load_data()
except FileNotFoundError:
    st.error("Data files not found in csv/. Run  python Log/Data_Source.py  first.")
    st.stop()

n_obs = len(returns)
if n_obs < MIN_ESTIMATION + MIN_EVAL:
    st.error(f"Only {n_obs} observations: need at least {MIN_ESTIMATION + MIN_EVAL}.")
    st.stop()

# --------------------------------------------------------------------------
# 4. Controls (brief 2.3: user must be able to change the evaluation window
#    length and the forecast horizon, and see the results update)
# --------------------------------------------------------------------------
st.sidebar.header("Race settings")

n_eval = st.sidebar.slider(
    "Evaluation window (trading days)",
    min_value=MIN_EVAL,
    max_value=n_obs - MIN_ESTIMATION,       # bounds stop impossible windows
    value=int(0.25 * n_obs),                # brief default: last 20-30%
    step=10,
    help="The last N days are kept out of estimation and used only to score forecasts.",
)
h = st.sidebar.radio("Forecast horizon h (days)", HORIZONS, horizontal=True)
scheme = st.sidebar.radio("Window scheme", ["Expanding", "Rolling"], horizontal=True,
                          help="Models are re-estimated at every forecast origin.")

st.sidebar.subheader("Naive benchmarks")
mean_bench = st.sidebar.selectbox("Mean race benchmark", ["zero", "mean"],
                                  help="evaluation.naive_mean_forecast(kind=...)")
var_bench_window = st.sidebar.number_input("Volatility benchmark window (days)",
                                           min_value=5, max_value=250, value=22,
                                           help="evaluation.naive_variance_forecast(window=...)")

# The split: estimation window first, evaluation window = last n_eval days
estimation = returns.iloc[:-n_eval]
evaluation_window = returns.iloc[-n_eval:]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Estimation window", f"{len(estimation)} days")
c2.metric("Evaluation window", f"{n_eval} days", f"{n_eval / n_obs:.0%} of sample",
          delta_color="off")
c3.metric("Forecast origin starts", str(evaluation_window.index[0].date()))
c4.metric("Horizon / scheme", f"h = {h}, {scheme.lower()}")

# --------------------------------------------------------------------------
# 5. Tabs: one per part of the brief
# --------------------------------------------------------------------------
tab_data, tab_models, tab_mean, tab_vol, tab_about = st.tabs(
    ["Data explorer", "Models & diagnostics", "Race 1: Mean",
     "Race 2: Volatility", "Method"]
)

# ---- 5.1 Data explorer (brief 2.5 dashboard; report section 2) -----------
with tab_data:
    st.subheader("Data explorer")
    todo("Data explorer", [
        "Price and return charts of the target and regressors, with the "
        "estimation / evaluation split marked on the date axis",
        "Descriptive statistics table (mean, sd, skew, kurtosis, Jarque-Bera)",
        "ADF stationarity tests on prices and returns (code in Log/Reproduce.py)",
        "Stylised facts: fat tails (histogram), volatility clustering (squared returns / ACF)",
        "Note on missing values and non-trading days (rows dropped where any series is missing)",
    ])

# ---- 5.2 Models & diagnostics (rubric 9.1: model implementation, 10 marks)
with tab_models:
    st.subheader("Models & diagnostics")
    st.caption("Fitted on the estimation window only: no evaluation data "
               "may be used to choose orders or specifications (brief 2.3).")
    col_ols, col_arima, col_garch = st.columns(3)
    with col_ols:
        todo("OLS with lagged regressors", [
            f"r_t = a + b' x_(t-1) + e_t,  x = lagged {', '.join(REGRESSORS)}",
            "Coefficient table with HAC standard errors",
            "Economic rationale for each regressor",
        ])
    with col_arima:
        todo("ARIMA", [
            "Order chosen by AIC/BIC on the estimation window only",
            "Ljung-Box test on residuals",
        ])
    with col_garch:
        todo("GARCH (arch package)", [
            "e.g. AR(1)-GARCH(1,1) with Student-t errors; justify the choice",
            "ARCH-LM test before, standardised-residual checks after",
        ])

# ---- 5.3 Race 1: conditional mean (rubric 9.1: forecasting design, 10 marks)
with tab_mean:
    st.subheader("Race 1: who forecasts the return best?")
    todo("Mean race", [
        f"Rolling/expanding out-of-sample forecasts at h = {h} for OLS, ARIMA "
        "(and ARIMA-GARCH mean) from src/models.py",
        f"Naive benchmark: ev.naive_mean_forecast(kind='{mean_bench}')",
        "Scoreboard: ev.mean_scoreboard(...) -> RMSE, MAE, ratios to benchmark, DM stat and p-value",
        "Extra DM test between the two mean models (OLS vs ARIMA)",
        "Plain-language verdict: ratio > 1 means the model LOSES to the naive forecast",
        "Chart: forecasts vs realised returns over the evaluation window",
        "Chart: ev.cumulative_loss_differential(...) per model, 'who is winning as time goes by'",
    ])
    # Wiring once models.py exists, for example:
    #   actual = evaluation_window[TARGET]
    #   forecasts = md.mean_forecasts(returns, TARGET, REGRESSORS, n_eval, h, scheme)
    #   forecasts["Naive"] = ev.naive_mean_forecast(returns[TARGET], kind=mean_bench).loc[actual.index]
    #   st.dataframe(ev.mean_scoreboard(actual, forecasts, benchmark="Naive", h=h))

# ---- 5.4 Race 2: conditional variance ------------------------------------
with tab_vol:
    st.subheader("Race 2: who forecasts the volatility best?")
    todo("Volatility race", [
        f"Rolling/expanding GARCH variance forecasts at h = {h}",
        "Realised variance proxy: squared daily return (brief FAQ)",
        f"Naive benchmark: ev.naive_variance_forecast(window={var_bench_window})",
        "Scoreboard: ev.volatility_scoreboard(...) -> RMSE on variance, QLIKE, ratios, DM on QLIKE",
        "Chart: forecast volatility vs realised squared returns",
        "Chart: cumulative QLIKE loss differential vs benchmark",
    ])

# ---- 5.5 Method notes (helps the report and the video walk-through) -----
with tab_about:
    st.subheader("How the race works")
    todo("Method notes", [
        "Window scheme and re-estimation at each forecast origin",
        "Loss functions (RMSE, MAE, QLIKE) and the Diebold-Mariano test written out",
        "Data source, sample period and download date",
        "Limitations",
    ])
