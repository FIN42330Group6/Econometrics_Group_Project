## import libraries
import os
import runpy
import sys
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

# Reuse the project's common scoring functions for the mean and volatility races.
sys.path.insert(0, os.path.join(ROOT, "src"))
import evaluation as ev


## Define model variables
TARGET = "Albemarle Corp" #dependent variable
REGRESSORS = ["S&P 500", "Copper Futures", "VIX"] #explanatory variables
VARIABLES = ["SPY_Lag", "Copper_Lag", "VIX_Lag"] #lagged explanatory variables

def prepare_data(rets, horizon):
    data = rets[[TARGET]+REGRESSORS].copy().sort_index()
    if data.index.has_duplicates:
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
def diagnostics(residuals, model_df = 0):
    residuals = pd.Series(residuals).dropna()
    lb = acorr_ljungbox(residuals, lags=[10], model_df = model_df, return_df=True)
    arch_test = het_arch(residuals, nlags=10)
    jb, jb_p, _, _ = jarque_bera(residuals)
    return pd.DataFrame({
        "Statistic": [lb["lb_stat"].iloc[0], arch_test[0], jb],
        "p-value": [lb["lb_pvalue"].iloc[0], arch_test[1], jb_p]
},index=["Ljung-Box", "ARCH", "Jarque-Bera"])

## OLS model
def fit_ols(train):
    X = sm.add_constant(train[VARIABLES], has_constant = "add")
    y = train[TARGET]
    #model = sm.OLS(y, X).fit()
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
        if (model.mle_retvals.get("converged", False) and np.isfinite(model.bic)):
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

def select_garch(train, scale = 100):
    results = []
    for name in GARCH_MODELS:
        model = fit_garch(train, name, scale)
        if model.convergence_flag == 0 and np.isfinite(model.bic):
            results.append({"Model": name, "AIC": model.aic, "BIC": model.bic})
    if not results:
        raise RuntimeError("No volatility models converged.")
    comparison = pd.DataFrame(results).sort_values(by="BIC")
    eligible = comparison[comparison["Model"] != "ARCH(1)"]
    if eligible.empty:
        raise RuntimeError("No GARCH models converged.")    
    best_model = eligible.iloc[0]["Model"]
    return best_model, comparison

## Model analysis and forecasting
def model_analysis(train, horizon = 1, scale = 100):
    # ACF & PACF of returns
    plot_acf(train[TARGET], lags = 30)
    plt.title("Albemarle Returns - ACF")
    plt.xlabel("Lag (Trading Days)")
    plt.ylabel("Autocorrelation")
    plt.savefig(os.path.join(CHART_DIR, f"ACF_h{horizon}.png"))
    plt.close()
    plot_pacf(train[TARGET], lags = 30, method = "ywm")
    plt.title("Albemarle Returns - PACF")
    plt.xlabel("Lag (Trading Days)")
    plt.ylabel("Partial Autocorrelation")
    plt.savefig(os.path.join(CHART_DIR, f"PACF_h{horizon}.png"))
    plt.close()
    # ACF of squared returns
    plot_acf(train[TARGET]**2, lags = 30)
    plt.title("Albemarle Squared Returns - ACF")
    plt.xlabel("Lag (Trading Days)")
    plt.ylabel("Autocorrelation")
    plt.savefig(os.path.join(CHART_DIR, f"Squared_ACF_h{horizon}.png"))
    plt.close()
    #OLS 
    ols = fit_ols(train)
    print("\nOLS Summary:\n", ols.summary())
    ols_tests = diagnostics(ols.resid)
    #ARIMA 
    arima_order, arima_comparison = select_arima(train)
    arima = fit_arima(train, arima_order)
    print("\nARIMA Model Comparison:\n", arima_comparison)
    print("\nSelected ARIMA:", arima_order)
    print(arima.summary())
    arima_tests = diagnostics(arima.resid[arima.loglikelihood_burn:], model_df=arima_order[0] + arima_order[2])
    #test for ARCH effects before fitting GARCH
    mean_residuals = train[TARGET] - train[TARGET].mean()
    arch_test = het_arch(mean_residuals, nlags=10)
    print("\nARCH-LM before GARCH")
    print("\nStatistic:", arch_test[0])
    print("ARCH Test p-value:", arch_test[1])
    #GARCH
    garch_name, garch_comparison = select_garch(train, scale)
    garch = fit_garch(train, garch_name, scale)
    print("\nGARCH Model Comparison:\n", garch_comparison)
    print("\nSelected GARCH:", garch_name)
    print(garch.summary())
    #diagnostics on standardised residuals
    garch_tests = diagnostics(garch.std_resid)
    #GARCH persistence
    persistence = (garch.params["alpha[1]"]+ garch.params["beta[1]"])
    print("\nGARCH Persistence:", persistence)
    #combine diagnostic results
    tests = pd.concat({"OLS": ols_tests, "ARIMA": arima_tests, "GARCH": garch_tests})
    print("\nModel Diagnostics:\n", tests.round(4))
    #explore model comaprisons and diagnostics
    arima_comparison.to_csv(os.path.join(CSV_DIR, f"ARIMA_Comparison_h{horizon}.csv"), index = False)
    garch_comparison.to_csv(os.path.join(CSV_DIR, f"GARCH_Comparison_h{horizon}.csv"), index = False)
    tests.to_csv(os.path.join(CSV_DIR, f"Model_Diagnostics_h{horizon}.csv"))
    #save estimation summaries
    with open(os.path.join(CSV_DIR, f"Model_Summaries_h{horizon}.txt"), "w") as f:
        f.write(str(ols.summary()))
        f.write("\n\n" + str(arima.summary()))
        f.write("\n\n" + str(garch.summary()))
    return arima_order, garch_name

## Rolling and expanding window forecasts
def generate_forecasts(rets, evaluation_window = 250, horizon = 1, window_type = "both", scale = 100, specification = None):
    if horizon not in [1,5]:
        raise ValueError("Choose horizon 1 or 5.")
    
    if window_type not in ["rolling", "expanding", "both"]:
        raise ValueError("Invalid window type.")
    
    if scale <= 0:
        raise ValueError("Scale must be positive.")
    
    #prepare estimation and evaluation samples
    data = prepare_data(rets, horizon)
    train, test = split_data(data, evaluation_window = evaluation_window, horizon = horizon)
    initial_window = len(train)
    split = len(data) - len(test)
    initial_start = split - horizon - initial_window + 1
    #select models using the initial estimation sample
    if specification is None:
        arima_order, _ = select_arima(train)
        garch_name, _ = select_garch(train, scale)
    else:
        arima_order, garch_name = specification
    #choose rolling or expanding windows
    if window_type == "both":
        methods = ["rolling", "expanding"]
    else:
        methods = [window_type]

    results = []

    for method in methods:
        print("\nRunning:", method)
        print("Horizon:", horizon)

        for i in range(split, len(data)):
            #forcast origin
            origin = i - horizon
            #rolling window: fixed starting observation
            if method == "rolling":
                start = origin - initial_window + 1
            #expand window
            else:
                start = initial_start

            sample = data.iloc[start:origin +1]
            ols = fit_ols(sample)
            X_future = sm.add_constant(data.iloc[[i]][VARIABLES], has_constant = "add")
            ols_forecast = ols.predict(X_future).iloc[0]
            #ARIMA forecast
            arima = fit_arima(sample, arima_order)
            if not arima.mle_retvals.get("converged", False):
                raise RuntimeError(f"ARIMA failed to converge at {data.index[origin]}")
            arima_forecast = arima.forecast(steps=horizon)[-1]
            #GARCH forecast
            garch = fit_garch(sample, garch_name, scale)
            if garch.convergence_flag != 0:
                raise RuntimeError(f"GARCH failed to converge at {data.index[origin]}")
            garch_forecast = garch.forecast(horizon=horizon, reindex=False)
            variance = garch_forecast.variance.iloc[-1, -1] / scale ** 2
            #naive benchmarks
            naive_mean = 0
            naive_variance = (sample[TARGET].tail(20)** 2).mean()
            actual_return = data[TARGET].iloc[i]
            realised_variance = actual_return ** 2
            #store forecasts
            results.append({
                "Date": data.index[i], 
                "Forecast_Origin": data.index[origin], 
                "Window_Type": method,
                "Horizon": horizon,
                "Estimation_Size": len(sample),
                "Actual_Return": actual_return,
                "OLS_Forecast": ols_forecast,
                "ARIMA_Forecast": arima_forecast,
                "Naive_Mean": naive_mean,
                "Realised_Variance": realised_variance,
                "GARCH_Forecast": variance,
                "Naive_Variance": naive_variance,
                "ARIMA_Order": str(arima_order),
                "GARCH_Model": garch_name
                })
            if (i - split + 1) % 50 == 0:
                print("Completed:", i - split +1, "of", len(test))
    forecasts = pd.DataFrame(results).set_index("Date")

    #basic forecast validation
    for method, group in forecasts.groupby("Window_Type"):
        assert len(group) == len(test)
        assert group.index.equals(test.index)
        assert (group["Forecast_Origin"] < group.index).all()
        assert (group["GARCH_Forecast"]> 0).all()
        assert (group["Naive_Variance"] > 0).all()
        assert np.isfinite(group.select_dtypes(include = "number").to_numpy()).all()

        if method == "rolling": 
            assert (group["Estimation_Size"] == initial_window).all()
        else:
            assert np.array_equal(group["Estimation_Size"].to_numpy(), np.arange(initial_window, initial_window + len(test)))
    print("\nAll forecast validation checks passed.")
    return forecasts

## Execute model analysis and forecasting
if __name__ == "__main__":
    evaluation_window = 250
    horizons = [1,5]
    window_type = "both"
    scale = 100
    all_forecasts = []

    for horizon in horizons:
        print("\n Forecast Horizon:", horizon)
        data = prepare_data(rets, horizon)
        train, test = split_data(data, evaluation_window = evaluation_window, horizon = horizon)
        print("\n Estimation observations:", len(train))
        print("Evaluation Observations:", len(test))
        print("Estimation start:", train.index.min())
        print("Estimation end:", train.index.max())
        print("Evaluation start", test.index.min())
        print("Evaluation end", test.index.max())

        specification = model_analysis(train, horizon = horizon, scale = scale)
        forecasts = generate_forecasts(rets, evaluation_window=evaluation_window, horizon = horizon, window_type = window_type, scale = scale, specification = specification)
        print("\nForecast Results:\n")
        print(forecasts.head())
        forecasts.to_csv(os.path.join(CSV_DIR, f"Forecasts_h{horizon}.csv"))
        all_forecasts.append(forecasts)

    combined_forecasts = pd.concat(all_forecasts)
    combined_forecasts.to_csv(os.path.join(CSV_DIR, "all_forecasts.csv"))

    # Score the two separate races on the same held-out dates. At horizon h,
    # each forecast for date t is made using information available through t-h.
    returns = rets[TARGET]
    mean_benchmark = ev.naive_mean_forecast(returns, kind="zero")
    scoreboards = []
    mean_dm_comparisons = []
    for horizon in horizons:
        # The benchmark also has to respect the horizon: for h=5, it can only
        # use returns through t-5 when forecasting date t.
        variance_benchmark = ev.naive_variance_forecast(
            returns, window=20, h=horizon
        )
        horizon_data = prepare_data(rets, horizon)
        _, evaluation = split_data(
            horizon_data, evaluation_window=evaluation_window, horizon=horizon
        )
        actual = evaluation[TARGET]
        mean_naive = mean_benchmark.reindex(actual.index)
        variance_naive = variance_benchmark.reindex(actual.index)
        realised_variance = actual ** 2

        horizon_forecasts = combined_forecasts[
            combined_forecasts["Horizon"] == horizon
        ]
        for method, group in horizon_forecasts.groupby("Window_Type"):
            mean_forecasts = {
                "Naive (zero)": mean_naive,
                "OLS": group["OLS_Forecast"],
                "ARIMA": group["ARIMA_Forecast"],
            }
            mean_board = ev.mean_scoreboard(
                actual, mean_forecasts, benchmark="Naive (zero)", h=horizon
            )
            mean_board.insert(0, "Race", "Mean")
            mean_board.insert(1, "Horizon", horizon)
            mean_board.insert(2, "Window_Type", method)

            # The brief also requires a direct comparison between the two
            # mean models. Negative DM means OLS has lower squared-error loss.
            dm_stat, dm_p = ev.diebold_mariano(
                ev.squared_errors(actual, group["OLS_Forecast"]),
                ev.squared_errors(actual, group["ARIMA_Forecast"]),
                h=horizon,
            )
            mean_dm_comparisons.append({
                "Horizon": horizon,
                "Window_Type": method,
                "Comparison": "OLS vs ARIMA (squared-error loss)",
                "DM stat": dm_stat,
                "DM p-value": dm_p,
            })

            variance_forecasts = {
                "Naive (20-day)": variance_naive,
                "GARCH": group["GARCH_Forecast"],
            }
            volatility_board = ev.volatility_scoreboard(
                realised_variance,
                variance_forecasts,
                benchmark="Naive (20-day)",
                h=horizon,
            )
            volatility_board.insert(0, "Race", "Volatility")
            volatility_board.insert(1, "Horizon", horizon)
            volatility_board.insert(2, "Window_Type", method)
            scoreboards.extend([mean_board, volatility_board])

            # Evaluation-window forecasts versus outcomes.
            dates = actual.index
            fig, ax = plt.subplots(figsize=(12, 5))
            ax.plot(dates, actual, label="Realised return", color="black", linewidth=0.8)
            ax.plot(dates, mean_naive, label="Naive (zero)", alpha=0.75)
            ax.plot(dates, group["OLS_Forecast"], label="OLS", alpha=0.8)
            ax.plot(dates, group["ARIMA_Forecast"], label="ARIMA", alpha=0.8)
            ax.set(title=f"Mean race forecasts, h={horizon}, {method}",
                   xlabel="Date", ylabel="Daily return (%)")
            ax.legend(ncol=4)
            fig.tight_layout()
            fig.savefig(os.path.join(CHART_DIR, f"Mean_Forecasts_h{horizon}_{method}.png"), dpi=150)
            plt.close(fig)

            fig, ax = plt.subplots(figsize=(12, 5))
            benchmark_mean_loss = ev.squared_errors(actual, mean_naive)
            for name, forecast in (("OLS", group["OLS_Forecast"]),
                                   ("ARIMA", group["ARIMA_Forecast"])):
                model_loss = ev.squared_errors(actual, forecast)
                cumulative = ev.cumulative_loss_differential(model_loss, benchmark_mean_loss)
                ax.plot(dates, cumulative, label=name)
            ax.axhline(0, color="black", linewidth=0.8)
            ax.set(title=f"Cumulative mean loss differential, h={horizon}, {method}",
                   xlabel="Date", ylabel="Cumulative benchmark loss minus model loss")
            ax.legend()
            fig.tight_layout()
            fig.savefig(os.path.join(CHART_DIR, f"Mean_Cumulative_Loss_h{horizon}_{method}.png"), dpi=150)
            plt.close(fig)

            fig, ax = plt.subplots(figsize=(12, 5))
            ax.plot(dates, realised_variance, label="Realised squared return", color="black", alpha=0.6)
            ax.plot(dates, variance_naive, label="Naive (20-day)", alpha=0.8)
            ax.plot(dates, group["GARCH_Forecast"], label="GARCH", alpha=0.8)
            ax.set(title=f"Volatility race forecasts, h={horizon}, {method}",
                   xlabel="Date", ylabel="Daily variance (% squared)")
            ax.legend()
            fig.tight_layout()
            fig.savefig(os.path.join(CHART_DIR, f"Volatility_Forecasts_h{horizon}_{method}.png"), dpi=150)
            plt.close(fig)

            fig, ax = plt.subplots(figsize=(12, 5))
            benchmark_qlike = ev.qlike_series(realised_variance, variance_naive)
            garch_qlike = ev.qlike_series(realised_variance, group["GARCH_Forecast"])
            cumulative_qlike = ev.cumulative_loss_differential(garch_qlike, benchmark_qlike)
            ax.plot(dates, cumulative_qlike, label="GARCH vs naive")
            ax.axhline(0, color="black", linewidth=0.8)
            ax.set(title=f"Cumulative QLIKE loss differential, h={horizon}, {method}",
                   xlabel="Date", ylabel="Cumulative benchmark QLIKE minus GARCH QLIKE")
            ax.legend()
            fig.tight_layout()
            fig.savefig(os.path.join(CHART_DIR, f"Volatility_Cumulative_QLIKE_h{horizon}_{method}.png"), dpi=150)
            plt.close(fig)

    race_scoreboards = pd.concat(scoreboards).rename_axis("Model").reset_index()
    def relative_verdict(ratio, metric):
        if pd.isna(ratio):
            return f"No ratio available for {metric}"
        if np.isclose(ratio, 1.0):
            result = "ties"
        elif ratio < 1:
            result = "beats"
        else:
            result = "loses to"
        return f"{result} naive benchmark on {metric}"

    race_scoreboards["Verdict"] = race_scoreboards.apply(
        lambda row: (
            "Benchmark" if row["Model"].startswith("Naive") else
            "; ".join([
                relative_verdict(row["RMSE ratio"], "RMSE"),
                relative_verdict(row["MAE ratio"], "MAE"),
            ]) if row["Race"] == "Mean" else
            "; ".join([
                relative_verdict(row["QLIKE ratio"], "QLIKE"),
                relative_verdict(row["RMSE ratio"], "variance RMSE"),
            ])
        ),
        axis=1,
    )
    race_scoreboards.to_csv(os.path.join(CSV_DIR, "Race_Scoreboards.csv"), index=False)
    pd.DataFrame(mean_dm_comparisons).to_csv(
        os.path.join(CSV_DIR, "Mean_DM_Comparisons.csv"), index=False
    )
    print("\nOut-of-sample race scoreboards (ratios below 1 beat the naive benchmark):")
    print(race_scoreboards.round(4).to_string(index=False))
    print("\nOLS versus ARIMA Diebold-Mariano comparisons:")
    print(pd.DataFrame(mean_dm_comparisons).round(4).to_string(index=False))

    print("Forecasting Complete")
    print("\nTotal forecasts:", len(combined_forecasts))
    print("\nResults saved in:", CSV_DIR)
