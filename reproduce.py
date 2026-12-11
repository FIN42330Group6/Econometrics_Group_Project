"""
reproduce.py: rebuilds every number shown in the app and the report.

Owner: Daniel Alvarez (Model Validation Lead)

Run from the repo root, after  pip install -r requirements.txt :
    python reproduce.py                # full run: data, checks, models, scoreboards
    python reproduce.py --skip-models  # only print the saved scoreboards (seconds)

Steps (each one is a script the app also relies on, so the numbers match by
construction, brief Section 6.2):
    1. Data         Dashboard/Data_Source.py  rebuilds csv/prices.csv and
                    csv/log_returns.csv from the frozen csv/raw_prices.csv
    2. Data checks  Dashboard/Reproduce.py    stationarity (ADF), normality (JB), charts
    3. Models       Dashboard/Quant.py        OLS, ARIMA and GARCH forecasts for h = 1 and 5,
                    rolling and expanding windows, scored with Dashboard/evaluation.py
    4. Results      prints csv/Race_Scoreboards.csv, race by race

The full run re-estimates ARIMA and GARCH at every forecast origin, so it takes
several minutes. The app's default settings (250-day evaluation window, zero
benchmark for the mean, 20-day benchmark for the variance) are the ones printed.
"""

import os
import runpy
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")   # save charts to files instead of opening windows

ROOT = Path(__file__).resolve().parent
DASHBOARD = ROOT / "Dashboard"
SCOREBOARDS = ROOT / "csv" / "Race_Scoreboards.csv"
sys.path.insert(0, str(DASHBOARD))           # so Quant.py can import evaluation.py

import pandas as pd  # noqa: E402


def run_step(number, title, script):
    """Run one of the team's scripts as if it were launched on its own."""
    print(f"\n{'=' * 78}\nStep {number}: {title}  ({script.relative_to(ROOT)})\n{'=' * 78}")
    start = time.time()
    runpy.run_path(str(script), run_name="__main__")
    print(f"\nStep {number} finished in {time.time() - start:.0f} s")


def print_scoreboards(path=SCOREBOARDS):
    """Print the saved scoreboards one race at a time, as the app shows them."""
    if not path.exists():
        sys.exit(f"{path.relative_to(ROOT)} not found: run  python reproduce.py  without --skip-models.")
    boards = pd.read_csv(path)
    print(f"\n{'=' * 78}\nResults: out-of-sample scoreboards (ratio below 1 = beats the naive forecast)\n{'=' * 78}")
    columns = {"Mean": ["Model", "RMSE", "MAE", "RMSE ratio", "MAE ratio", "DM stat", "DM p-value"],
               "Volatility": ["Model", "RMSE", "QLIKE", "RMSE ratio", "QLIKE ratio", "DM stat", "DM p-value"]}
    for (race, h, window), board in boards.groupby(["Race", "Horizon", "Window_Type"], sort=False):
        print(f"\n{race} race, h = {h}, {window} window")
        print(board[columns[race]].round(4).to_string(index=False))


if __name__ == "__main__":
    if "--skip-models" not in sys.argv:
        run_step(1, "Data", DASHBOARD / "Data_Source.py")
        run_step(2, "Data checks", DASHBOARD / "Reproduce.py")
        run_step(3, "Models and forecast evaluation", DASHBOARD / "Quant.py")
    print_scoreboards()
