"""
evaluation.py: the Model Validation layer of our Forecasting Horserace.

Owner: Daniel Alvarez (Model Validation Lead)

This module scores forecasts. It does not fit any model: it receives the
realised values and the forecasts produced by models.py, and answers:
    1. How large are each model's errors?        (loss functions)
    2. Does the model beat the naive forecast?   (loss ratios)
    3. Is the difference real or just noise?     (Diebold-Mariano test)

The brief requires us to write the losses, ratios and Diebold-Mariano test
ourselves. Every function has its formula in the docstring, and
tests/test_evaluation.py checks each one against small hand-worked examples:
run  python tests/test_evaluation.py  after any change.

TEAM, PLEASE READ: interface contract with models.py
-------------------------------------------------------------------------
* Realised values and forecasts are pandas Series (or arrays) of the SAME
  length, aligned on the same dates.
* forecasts[t] must use only information available at the forecast origin
  (t - h). No look-ahead: this is checked by the naive-benchmark tests.
* No NaN inside the evaluation window: trim the warm-up period first.
  Every scoring function raises a ValueError if it finds a NaN.
* Mean race: returns in % per day. Volatility race: variances in %^2,
  realised proxy = squared daily return.
* Pass the forecasts of one race as a dict {model name: series}, including
  the naive benchmark, e.g. {"Naive": ..., "OLS (expanding)": ...,
  "OLS (rolling)": ...}.
-------------------------------------------------------------------------
"""

import numpy as np
import pandas as pd
from scipy import stats


# --------------------------------------------------------------------------
# 0. Input checks (helper code)
# --------------------------------------------------------------------------
def _as_arrays(*series):
    """Turn inputs into float numpy arrays and check they line up.

    Raises ValueError if the inputs have different lengths, are empty or
    contain NaN. A validator must fail loudly, never score incomplete data.
    """
    arrays = [np.asarray(s, dtype=float) for s in series]
    lengths = {len(a) for a in arrays}
    if len(lengths) != 1:
        raise ValueError(f"inputs have different lengths: {sorted(lengths)}")
    if lengths == {0}:
        raise ValueError("inputs are empty")
    if any(np.isnan(a).any() for a in arrays):
        raise ValueError("inputs contain NaN: trim the evaluation window first")
    return arrays


# --------------------------------------------------------------------------
# 1. Naive benchmarks
# --------------------------------------------------------------------------
def naive_mean_forecast(returns, kind="zero", h=1):
    """h-step-ahead naive forecast of the return.

    kind="zero": forecast_t = 0 (uses no past data, so it is the same for any h)
    kind="mean": forecast_t = average of r_1, ..., r_{t-h} (expanding mean)
    h: forecast horizon in days (default 1)

    Each forecast for day t uses only information available up to day t-h,
    implemented with an h-period lag, to avoid look-ahead bias.
    The first h values of the "mean" forecast are therefore NaN.

    Returns a pandas Series with the same index as `returns`.
    """
    if h < 1:
        raise ValueError(f"h must be at least 1, got {h}")
    returns = pd.Series(returns, dtype=float)
    if kind == "zero":
        return pd.Series(0.0, index=returns.index)
    elif kind == "mean":
        return returns.expanding().mean().shift(h)
    else:
        raise ValueError(f"kind must be 'zero' or 'mean', got {kind!r}")
    


def naive_variance_forecast(returns, window=22, h=1):
    """h-step-ahead naive forecast of the variance.

    forecast_t = average of r^2 over the `window` days ending at day t-h:
                 (r_{t-h}^2 + ... + r_{t-h-window+1}^2) / window
    h: forecast horizon in days (default 1)

    Square first, then average: the mean of the squares measures the size of
    the moves, while the square of the mean would let ups and downs cancel.
    The first window + h - 1 values are NaN (no full window of past data yet).
    """
    if h < 1:
        raise ValueError(f"h must be at least 1, got {h}")
    returns = pd.Series(returns, dtype=float)
    return (returns ** 2).rolling(window=window).mean().shift(h)


# --------------------------------------------------------------------------
# 2. Loss functions: one number per model (smaller = better)
# --------------------------------------------------------------------------
def squared_errors(actual, forecast):
    """e_t^2 = (y_t - f_t)^2, one value per day. Returns a numpy array.
    (Used by rmse and by the Diebold-Mariano test.)"""
    y, f = _as_arrays(actual, forecast)
    return (y - f) ** 2


def rmse(actual, forecast):
    """Root mean squared error: sqrt( (1/T) * sum (y_t - f_t)^2 ).
    Punishes large errors heavily."""
    return float(np.sqrt(np.mean(squared_errors(actual, forecast))))


def mae(actual, forecast):
    """Mean absolute error: (1/T) * sum |y_t - f_t|.
    Treats every unit of error the same."""
    y, f = _as_arrays(actual, forecast)
    return float(np.mean(np.abs(y - f)))


def qlike_series(realised_var, forecast_var):
    """QLIKE loss for each day: L_t = ln(h_t) + sigma2_t / h_t

    sigma2_t = realised variance proxy (squared return)
    h_t      = forecast variance (must be > 0)

    We use ln(h) + sigma2/h because sigma2 = r^2 can be exactly zero and ln(0) fails.
    Raises ValueError if any forecast variance is <= 0.
    """
    sigma2_t, h_t = _as_arrays(realised_var, forecast_var)
    if np.any(h_t <= 0):
        raise ValueError("Variance must be strictly positive (> 0).")
    return np.log(h_t) + sigma2_t / h_t


def qlike(realised_var, forecast_var):
    """Average QLIKE over the evaluation window: mean of qlike_series."""
    return float(np.mean(qlike_series(realised_var, forecast_var)))


# --------------------------------------------------------------------------
# 3. Relative accuracy
# --------------------------------------------------------------------------
def loss_ratio(model_loss, benchmark_loss):
    """model_loss / benchmark_loss.

    < 1: the model beats the naive forecast.  > 1: it loses (say so plainly).
    Returns NaN if the benchmark loss is zero, so the app never crashes.
    The interpretation in words belongs in the app and the report, not here.
    """
    if benchmark_loss == 0:
        return np.nan
    return model_loss / benchmark_loss


# --------------------------------------------------------------------------
# 4. Diebold-Mariano test of equal predictive accuracy
# --------------------------------------------------------------------------
def diebold_mariano(loss_model, loss_bench, h=1, lags=None):
    """DM test that two forecasts are equally accurate.

    Inputs are the PER-DAY losses of each forecast (e.g. squared errors).

    d_t   = L_model,t - L_bench,t          (loss differential)
    d_bar = (1/T) * sum d_t
    H0: E[d_t] = 0  (equal accuracy)     H1: E[d_t] != 0

    Long-run variance with Newey-West (Bartlett) weights:
        gamma_k = (1/T) * sum_{t=k+1}^{T} (d_t - d_bar)(d_{t-k} - d_bar)
        LRV     = gamma_0 + 2 * sum_{k=1}^{L} (1 - k/(L+1)) * gamma_k
    with L = lags, default h - 1 (an h-step forecast error is correlated over
    h - 1 days, so h = 1 means no lags and DM is a plain t-test on d).

        DM = d_bar / sqrt(LRV / T)   ~ N(0, 1) under H0
        p  = 2 * (1 - Phi(|DM|))

    Sign: DM < 0 means the MODEL has the lower average loss.
    If LRV <= 0 (e.g. identical forecasts) returns (nan, nan) instead of
    crashing: the app must survive any input.

    Returns (dm_statistic, p_value).
    """
    lm, lb = _as_arrays(loss_model, loss_bench)
    d = lm - lb
    T = len(d)
    d_bar = np.mean(d)

    L = h - 1 if lags is None else lags

    dc = d - d_bar
    lrv = np.sum(dc ** 2) / T                      # gamma_0
    for k in range(1, L + 1):
        gamma_k = np.sum(dc[k:] * dc[:-k]) / T     # day t times day t-k
        lrv += 2 * (1 - k / (L + 1)) * gamma_k

    if lrv <= 0:
        return np.nan, np.nan

    dm = d_bar / np.sqrt(lrv / T)
    p = 2 * stats.norm.sf(abs(dm))                 # sf(x) = 1 - Phi(x)
    return float(dm), float(p)


# --------------------------------------------------------------------------
# 5. Outputs for the dashboard
# --------------------------------------------------------------------------
def cumulative_loss_differential(loss_model, loss_bench):
    """Running total of (L_bench,t - L_model,t).

    Rising line = the model is winning as time goes by; falling = losing.
    This is the "who is winning as time goes by" plot in the brief.
    Returns a numpy array of length T.
    """
    lm, lb = _as_arrays(loss_model, loss_bench)
    return np.cumsum(lb - lm)


def mean_scoreboard(actual, forecasts, benchmark, h=1):
    """Scoreboard for the mean race.

    actual    : realised returns over the evaluation window
    forecasts : dict {model name: forecast series}, must include `benchmark`
    benchmark : the key of the naive forecast in `forecasts`

    One row per model: RMSE, MAE, RMSE ratio, MAE ratio, DM stat, DM p-value.
    Ratios and DM are against the benchmark (DM on squared errors).
    The benchmark's own row has ratio 1 and DM = NaN.
    Returns a pandas DataFrame indexed by model name.
    """
    bench = forecasts[benchmark]
    bench_se = squared_errors(actual, bench)
    bench_rmse, bench_mae = rmse(actual, bench), mae(actual, bench)

    rows = {}
    for name, f in forecasts.items():
        model_rmse, model_mae = rmse(actual, f), mae(actual, f)
        if name == benchmark:
            dm_stat, dm_p = np.nan, np.nan
        else:
            dm_stat, dm_p = diebold_mariano(squared_errors(actual, f), bench_se, h=h)
        rows[name] = {
            "RMSE": model_rmse,
            "MAE": model_mae,
            "RMSE ratio": loss_ratio(model_rmse, bench_rmse),
            "MAE ratio": loss_ratio(model_mae, bench_mae),
            "DM stat": dm_stat,
            "DM p-value": dm_p,
        }
    return pd.DataFrame(rows).T


def volatility_scoreboard(realised_var, forecasts, benchmark, h=1):
    """Scoreboard for the volatility race.

    realised_var : realised variance proxy (squared daily returns, %^2)
    forecasts    : dict {model name: forecast variance}, must include `benchmark`
    benchmark    : the key of the naive variance forecast in `forecasts`

    One row per model: RMSE (on the variance), QLIKE, RMSE ratio,
    QLIKE ratio, DM stat, DM p-value.
    The DM test uses the per-day QLIKE losses: QLIKE is robust to the noise
    in the squared-return proxy, so it is the fairer judge of a variance
    forecast. The benchmark's own row has ratio 1 and DM = NaN.
    Returns a pandas DataFrame indexed by model name.
    """
    bench = forecasts[benchmark]
    bench_ql = qlike_series(realised_var, bench)
    bench_rmse, bench_qlike = rmse(realised_var, bench), qlike(realised_var, bench)

    rows = {}
    for name, f in forecasts.items():
        model_rmse, model_qlike = rmse(realised_var, f), qlike(realised_var, f)
        if name == benchmark:
            dm_stat, dm_p = np.nan, np.nan
        else:
            dm_stat, dm_p = diebold_mariano(qlike_series(realised_var, f), bench_ql, h=h)
        rows[name] = {
            "RMSE": model_rmse,
            "QLIKE": model_qlike,
            "RMSE ratio": loss_ratio(model_rmse, bench_rmse),
            "QLIKE ratio": loss_ratio(model_qlike, bench_qlike),
            "DM stat": dm_stat,
            "DM p-value": dm_p,
        }
    return pd.DataFrame(rows).T