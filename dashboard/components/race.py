"""
race.py: the link between the models (quant.py), the scoring
(evaluation.py) and the interface (streamlit_app.py).

It contains no econometrics of its own. Forecasts come from
quant.generate_forecasts and every score comes from evaluation.py, so the app
shows the same numbers as the scripts by construction (brief 6.2).

Re-estimating the models every day is slow (several minutes for a long
evaluation window), so finished runs are kept as CSV files:
  * 250 days: csv/Forecasts_h1.csv and _h5.csv, written by quant.py
  * other lengths: csv/app_runs/, written by this module

To build the saved runs for the longer windows:  python dashboard/components/race.py
"""

import ast
import hashlib
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")      # quant.py imports pyplot: never open a window from the app
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]           # the project folder
ANALYSIS = ROOT / "analysis"                         # holds quant.py and evaluation.py
if str(ANALYSIS) not in sys.path:
    sys.path.insert(0, str(ANALYSIS))

import evaluation as ev  # noqa: E402
import quant  # noqa: E402

CSV_DIR = ROOT / "csv"
RUN_DIR = CSV_DIR / "app_runs"

TARGET = quant.TARGET
HORIZONS = [1, 5]
WINDOWS = ["rolling", "expanding"]
ESTIMATION_DAYS = 750          # initial_window default in quant.split_data
BASE_EVAL = 250                # evaluation window used by quant.py
EVAL_OPTIONS = range(250, 1001, 50)      # evaluation windows offered in the app
COMPARE_EVALS = [250, 500, 750, 1000]    # the ones compared side by side
SIGNIFICANCE = 0.05


# --------------------------------------------------------------------------
# 1. Samples and forecasts
# --------------------------------------------------------------------------
def samples(horizon, n_eval):
    """(data, train, test) exactly as quant.generate_forecasts builds them."""
    data = quant.prepare_data(quant.rets, horizon)
    train, test = quant.split_data(data, evaluation_window=n_eval, horizon=horizon)
    return data, train, test


# The parts of quant.py that only draw charts and print tests: the saved
# forecasts never use them, so editing them must not discard the runs
NOT_FORECASTING = {"model_analysis", "diagnostics"}


def _model_code(source):
    """The text of quant.py that can affect a forecast: everything except
    NOT_FORECASTING, the 'if __name__' block and comments between functions."""
    parts = []
    for node in ast.parse(source).body:
        if getattr(node, "name", None) in NOT_FORECASTING:
            continue
        if isinstance(node, ast.If) and "__name__" in ast.unparse(node.test):
            continue
        parts.append(ast.get_source_segment(source, node))
    return "\n".join(parts)


def _fingerprint():
    """Short code that changes when the models or the data change, so that a
    saved run from an older version of the models is never shown by mistake."""
    digest = hashlib.md5()
    source = (ANALYSIS / "quant.py").read_text(encoding="utf-8")
    digest.update(_model_code(source).encode())
    # Six decimals: rebuilding the CSV changes the returns by rounding noise only
    digest.update(quant.rets.to_csv(float_format="%.6f", lineterminator="\n").encode())
    return digest.hexdigest()[:8]


def _run_path(horizon, n_eval, window):
    return RUN_DIR / f"Forecasts_h{horizon}_n{n_eval}_{window}_{_fingerprint()}.csv"


def load_saved(horizon, n_eval, window):
    """Saved forecasts for these settings, or None if they have not been run."""
    path = (CSV_DIR / f"Forecasts_h{horizon}.csv" if n_eval == BASE_EVAL
            else _run_path(horizon, n_eval, window))
    if not path.exists():
        return None
    frame = pd.read_csv(path, parse_dates=["Date", "Forecast_Origin"]).set_index("Date")
    frame = frame[frame["Window_Type"] == window]
    # Only trust the file if it covers exactly the days we are about to score
    _, _, test = samples(horizon, n_eval)
    if not frame.index.equals(test.index):
        return None
    if not np.allclose(frame["Actual_Return"], test[TARGET]):
        return None
    return frame


def run_forecasts(horizon, n_eval, window):
    """Run the models day by day (slow) and save the result."""
    frame = quant.generate_forecasts(quant.rets, evaluation_window=n_eval,
                                     horizon=horizon, window_type=window)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(_run_path(horizon, n_eval, window))
    return frame


# --------------------------------------------------------------------------
# 2. Scoring the two races
# --------------------------------------------------------------------------
def mean_race(frame, horizon, benchmark="zero"):
    """Race 1. Returns (actual returns, {model: forecasts}, scoreboard)."""
    actual = frame["Actual_Return"]
    naive = ev.naive_mean_forecast(quant.rets[TARGET], kind=benchmark, h=horizon)
    forecasts = {
        "Naive": naive.reindex(actual.index),
        "OLS": frame["OLS_Forecast"],
        "ARIMA": frame["ARIMA_Forecast"],
        "GARCH mean": frame["GARCH_Mean_Forecast"],
    }
    return actual, forecasts, ev.mean_scoreboard(actual, forecasts, "Naive", h=horizon)


def volatility_race(frame, horizon, window=20):
    """Race 2. Returns (squared returns, {model: variances}, scoreboard)."""
    realised = frame["Realised_Variance"]
    naive = ev.naive_variance_forecast(quant.rets[TARGET], window=window, h=horizon)
    forecasts = {
        "Naive": naive.reindex(realised.index),
        "GARCH": frame["GARCH_Forecast"],
    }
    return realised, forecasts, ev.volatility_scoreboard(realised, forecasts, "Naive", h=horizon)


def ols_vs_arima(actual, forecasts, horizon):
    """Diebold-Mariano test between the two mean models (brief 2.4).
    Negative statistic: OLS has the smaller squared errors."""
    return ev.diebold_mariano(ev.squared_errors(actual, forecasts["OLS"]),
                              ev.squared_errors(actual, forecasts["ARIMA"]), h=horizon)


def verdict(board, loss):
    """Who won, in plain words. Returns (headline, explanation)."""
    ratios = board[f"{loss} ratio"].drop("Naive")
    best = ratios.idxmin()
    ratio, p = float(ratios[best]), float(board.loc[best, "DM p-value"])
    gap = f"{abs(ratio - 1):.2%}"

    if ratio >= 1:
        runner = f"The closest model, {best}," if len(ratios) > 1 else best
        article = "an" if loss == "RMSE" else "a"
        return ("No model beats the naive forecast" if len(ratios) > 1
                else f"{best} doesn't beat the naive forecast",
                f"{runner} has {article} {loss} {gap} higher (Diebold-Mariano p = {p:.2f}).")
    if p < SIGNIFICANCE:
        return (f"{best} beats the naive forecast",
                f"Its {loss} is {gap} lower, and the difference is statistically "
                f"significant (Diebold-Mariano p = {p:.3f}).")
    return (f"{best} leads, but not significantly",
            f"Its {loss} is {gap} lower than the naive forecast's. A gap this size could "
            f"easily be luck (Diebold-Mariano p = {p:.2f}), so we can't call it a win.")


def saved_runs_stamp():
    """Names and change times of every saved run. It changes whenever a run is
    added or rebuilt, so a cache keyed on it never shows stale results."""
    files = [*CSV_DIR.glob("Forecasts_h*.csv"), *RUN_DIR.glob("*.csv")]
    return tuple(sorted((f.name, f.stat().st_mtime) for f in files))


def sweep(mean_benchmark="zero", var_window=20):
    """Both races, for every saved run the sidebar can show
    (HORIZONS x WINDOWS x EVAL_OPTIONS). One row per model and run:
    race, days, horizon, window, model, ratio (RMSE or QLIKE) and DM p-value."""
    rows = []
    for days in EVAL_OPTIONS:
        for horizon in HORIZONS:
            for window in WINDOWS:
                frame = load_saved(horizon, days, window)
                if frame is None:
                    continue
                boards = (("return", mean_race(frame, horizon, mean_benchmark)[2], "RMSE"),
                          ("volatility", volatility_race(frame, horizon, var_window)[2], "QLIKE"))
                for name, board, loss in boards:
                    for model, row in board.drop("Naive").iterrows():
                        rows.append({"race": name, "days": days, "horizon": horizon,
                                     "window": window, "model": model,
                                     "ratio": float(row[f"{loss} ratio"]),
                                     "p": float(row["DM p-value"])})
    return pd.DataFrame(rows)


def outcome(ratio, p):
    """One-phrase result for a scoreboard row."""
    if np.isnan(p):
        return "Benchmark"
    word = "Better" if ratio < 1 else "Worse"
    return f"{word} (significant)" if p < SIGNIFICANCE else f"{word}, not significant"


# --------------------------------------------------------------------------
# 3. Build the saved runs
# --------------------------------------------------------------------------
def _job(settings):
    horizon, n_eval, window = settings
    try:
        if load_saved(horizon, n_eval, window) is None:
            run_forecasts(horizon, n_eval, window)
        return f"h={horizon}, {n_eval} days, {window}: ready"
    except (RuntimeError, ValueError) as error:
        return f"h={horizon}, {n_eval} days, {window}: FAILED ({error})"


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    # Longest first, so that no long run is left over at the end
    jobs = [(h, n, w) for n in reversed(EVAL_OPTIONS) for h in HORIZONS for w in WINDOWS]
    with ProcessPoolExecutor(max_workers=6) as pool:
        for line in pool.map(_job, jobs):
            print(line, flush=True)
