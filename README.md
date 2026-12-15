# The Forecasting Grand Prix

Can econometric models forecast the daily return and volatility of **Albemarle Corp (ALB)**,
the lithium producer, better than a naive guess? Three models (OLS, ARIMA and GARCH) are
tested on trading days they have never seen. The S&P 500 (via the SPY fund), copper futures
and the VIX are used as explanatory variables.

There are two "races":

- **Return race**: OLS, ARIMA and the GARCH mean against a naive forecast (zero return or
  average past return), scored with RMSE and MAE.
- **Volatility race**: GARCH against a naive forecast (average of recent squared returns),
  scored with RMSE and QLIKE.

Each model is compared with the naive forecast using the Diebold-Mariano test.

Data: daily prices from 4 January 2016 to 30 October 2026, downloaded once from Yahoo Finance
and saved in `csv/raw_prices.csv`, so every run uses exactly the same data.

The code is split into two folders:

- **`analysis/`**: the econometrics we wrote: data, tests, models, forecasts and scoring.
  Run on its own, it produces every result.
- **`dashboard/`**: the code that builds the website. It imports the models and the scoring
  from `analysis/` and contains no econometrics of its own, so the website shows exactly the
  same numbers.

---

## 1. Running the code

### 1.1 What you need

- **Python 3.12** (tested with 3.12; 3.11 or later should work)
- The packages listed in `requirements.txt`

Run every command below from **this folder** (the one that holds this README).

### 1.2 Install the packages

We recommend a fresh virtual environment:

```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate

# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Then install:

```bash
pip install -r requirements.txt
```

### 1.3 Open the website (the main deliverable)

```bash
streamlit run dashboard/streamlit_app.py
```

The website opens in your browser at <http://localhost:8501>. If it doesn't, open that
address yourself. Press `Ctrl+C` in the terminal to stop it.

All results are already saved in `csv/`, so the website opens in a few seconds and doesn't
need an internet connection.

### 1.4 Rebuild every number from scratch (optional)

```bash
python reproduce.py
```

This runs the full pipeline in order and prints the final scoreboards:

| Step | Script | What it does |
|---|---|---|
| 1. Data | `analysis/data_source.py` | Builds `csv/prices.csv` and `csv/log_returns.csv` from the saved download `csv/raw_prices.csv` |
| 2. Data checks | `analysis/data_checks.py` | Descriptive statistics, stationarity (ADF) and normality (Jarque-Bera) tests, charts in `charts/` |
| 3. Models | `analysis/quant.py` | Estimates OLS, ARIMA and GARCH again before every forecast, for 1-day and 5-day horizons and rolling and expanding windows, then scores them |
| 4. Results | (printed) | The scoreboards from `csv/Race_Scoreboards.csv`, race by race |

It takes about one minute on a recent laptop (up to a few minutes on older ones).

Each script can also be run on its own, for example `python analysis/quant.py`. A script
builds the datasets first if they are missing.

To print only the saved scoreboards, without re-estimating anything:

```bash
python reproduce.py --skip-models
```

> **Note:** ARIMA and GARCH are fitted by numerical optimisation, so re-running on another
> computer can change the last decimals (around the 3rd or 4th) of the saved forecasts. The
> conclusions don't change.

### 1.5 Run the tests (optional)

The scoring functions (RMSE, MAE, QLIKE, ratios, Diebold-Mariano) are checked against small
examples worked out by hand:

```bash
python tests/test_evaluation.py        # or:  pytest tests
```

Expected result: `22/22 passing`.

### 1.6 Folder layout

```
README.md                    this file
reproduce.py                 rebuilds every number (section 1.4)
requirements.txt             the Python packages
Group_Assignment.pdf         the assignment document

analysis/                    THE ECONOMETRICS (our code)
    data_source.py           builds the datasets from the saved download
    data_checks.py           descriptive statistics, ADF and Jarque-Bera tests, charts
    quant.py                 OLS, ARIMA and GARCH, and the day-by-day forecasts
    evaluation.py            losses, ratios and the Diebold-Mariano test

dashboard/                   THE WEBSITE
    streamlit_app.py         the page itself: start the website with this file
    components/
        race.py              loads the saved forecasts and scores the two races
        charts.py            every chart
        events.py            the market events marked on the charts
        formula_one.py       the Formula 1 theme, the tables and the animated race
        race_animation.html  the animated race
    static/                  the website's font
    .streamlit/              the website's settings (hidden folder on macOS and Linux)

csv/                         data, forecasts and results
    app_runs/                saved forecasts for the longer evaluation windows
charts/                      the charts made by data_checks.py and quant.py
tests/                       the checks for analysis/evaluation.py
```

---

## 2. Using the website

### 2.1 Race settings (left sidebar)

The settings apply to every tab.

| Setting | What it changes |
|---|---|
| **Evaluation window** | How many of the most recent trading days are kept aside to score the forecasts (250 to 1,000, in steps of 50). The models never see these days when they are estimated. |
| **Forecast horizon** | **1 day ahead** or **5 days ahead**. "5 days ahead" means the one-day return on the fifth trading day from now, not the total return over the week. |
| **Estimation window** | **Rolling**: the models always use the latest 750 days. **Expanding**: they start with 750 days and keep every day added since. Either way, the models are estimated again before every forecast. |
| **Naive benchmarks: Return forecast** | What the naive forecast for the return is: **Zero return** or **Average past return**. |
| **Naive benchmarks: Volatility** | How many recent days the naive volatility forecast averages (5 to 250, 20 by default). |

Every combination of evaluation window, horizon and estimation window has already been run
and saved. If you ever see **"These settings haven't been run yet"**, click
**Run this race**. It takes a few minutes, and the result is saved for next time.

### 2.2 The tabs

| Tab | What you'll find |
|---|---|
| **Overview** | Two panels, folded up until you click them: why we chose Albemarle, and what we learned from the races. |
| **Data** | The four series as prices or daily changes, the distribution of each series, correlations, volatility clustering, descriptive statistics and the ADF stationarity tests. |
| **Models** | Each model estimated on the first estimation window. **OLS**: coefficients with robust (HAC) standard errors and fitted against actual returns. **ARIMA**: ACF/PACF and the comparison of candidate orders by information criteria. **GARCH**: the estimated volatility and the comparison of candidate models. **Diagnostics**: autocorrelation of the errors and of the squared errors, and Q-Q plots. |
| **Results** | The summary: how many days the models learn from and forecast, the headline result of each race, each model's lead over the naive forecast, and whether the horizon and the evaluation or estimation window change the conclusion. |
| **Return race** | The scoreboard for the return forecasts (RMSE, MAE, ratios to the naive forecast, Diebold-Mariano test), an animated race showing which model is ahead over time, and forecasts against actual returns. |
| **Volatility race** | The same for volatility: GARCH against the naive forecast, scored with RMSE and QLIKE. |

### 2.3 How to read the results

- A **ratio below 1** means the model beats the naive forecast. A ratio above 1 means it does
  worse.
- **Diebold-Mariano p-value**: below 0.05 means the difference from the naive forecast is
  statistically significant. Above it, the gap could easily be luck.
- A **negative DM statistic** means the model has the smaller errors.
- The vertical lines on the "Forecasts against what happened" charts mark big market events
  (for example the April 2025 tariff announcements) that fall inside the evaluation window.

### 2.4 Other features

- **Formula 1 theme** (switch at the top right): turns the racing look on or off. With it off,
  the website uses a plain light layout.
- Hover over any chart to see the exact values. Most charts can be zoomed by dragging.
- Hover over the **?** icon next to a setting or figure for a short explanation.
