"""
streamlit_app.py: the Streamlit front end of our project, The Forecasting Grand Prix.

How to run (from the repo root):
    pip install -r requirements.txt
    streamlit run dashboard/streamlit_app.py

This file only builds the interface. The econometrics is in the analysis folder:
    analysis/data_source.py        downloads the data and builds the CSV files
    analysis/data_checks.py        descriptive statistics and charts, without the app
    analysis/quant.py              the models and the day-by-day forecasts
    analysis/evaluation.py         losses, ratios and the Diebold-Mariano test
and the rest of the website is in the dashboard folder:
    components/race.py             loads or runs the forecasts and scores the two races
    components/charts.py           every chart
    components/events.py           the market events marked on the charts
    components/formula_one.py      the Formula 1 theme, the tables and the animated race
    dashboard_text.md              the text panels: "Why Albemarle?" and "What we learned"
"""

# --------------------------------------------------------------------------
# 0. Package check: fail with a clear message instead of a traceback
# --------------------------------------------------------------------------
import importlib.util
import re
import sys
from pathlib import Path

REQUIRED_PACKAGES = ["streamlit", "numpy", "pandas", "scipy", "statsmodels",
                     "arch", "yfinance", "plotly", "matplotlib"]
missing = [name for name in REQUIRED_PACKAGES if importlib.util.find_spec(name) is None]
if missing:
    sys.exit("Missing packages: " + ", ".join(missing) + "\n"
             "Install everything with:  pip install -r requirements.txt")

# --------------------------------------------------------------------------
# 1. Imports and settings
# --------------------------------------------------------------------------
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from scipy import stats  # noqa: E402
from statsmodels.stats.diagnostic import het_arch  # noqa: E402
from statsmodels.stats.stattools import jarque_bera  # noqa: E402
from statsmodels.tsa.stattools import adfuller  # noqa: E402

HERE = Path(__file__).resolve().parent      # the dashboard folder
DATA_DIR = HERE.parent / "csv"
TEXT_FILE = HERE / "dashboard_text.md"      # the text panels, kept out of the code
for folder in (HERE.parent / "analysis", HERE / "components"):   # our own modules
    sys.path.insert(0, str(folder))

st.set_page_config(page_title="The Forecasting Grand Prix", page_icon="🏎️", layout="wide")

if not all((DATA_DIR / name).exists() for name in ("prices.csv", "log_returns.csv")):
    st.error("Data files not found in csv/. Run `python analysis/data_source.py` first.")
    st.stop()

import charts  # noqa: E402
import events  # noqa: E402
import evaluation as ev  # noqa: E402
import formula_one  # noqa: E402
import race  # noqa: E402
from race import quant  # noqa: E402

TARGET, REGRESSORS = race.TARGET, quant.REGRESSORS
SCALE = 100             # quant.py multiplies returns by this before fitting GARCH
UNITS = {"Albemarle Corp": "%", "S&P 500": "%", "Copper Futures": "%", "VIX": "points"}
PRICE_UNITS = {"Albemarle Corp": "US$", "S&P 500": "US$",
               "Copper Futures": "US$ per lb", "VIX": "index points"}


# --------------------------------------------------------------------------
# 2. Cached calculations
# --------------------------------------------------------------------------
@st.cache_data
def load_data():
    """Prices, returns (log returns in % per day; VIX in daily changes) and the
    number of days dropped because at least one series had no price."""
    prices = pd.read_csv(DATA_DIR / "prices.csv", index_col=0, parse_dates=True)
    raw, dropped = DATA_DIR / "raw_prices.csv", 0
    if raw.exists():
        dropped = int(pd.read_csv(raw, index_col=0).isna().any(axis=1).sum())
    return prices, quant.rets, dropped


@st.cache_data
def describe_data(prices, returns):
    """Descriptive statistics and ADF tests, as in data_checks.py."""
    summary, adf = {}, {"Prices": {}, "Returns": {}}
    for name in returns.columns:
        series = returns[name]
        jb, jb_p, skewness, kurt = jarque_bera(series)
        summary[f"{name} ({UNITS[name]})"] = {
            "Mean": series.mean(), "Std dev": series.std(), "Min": series.min(),
            "Max": series.max(), "Skewness": skewness, "Kurtosis": kurt,
            "Jarque-Bera": jb, "JB p-value": jb_p}
        for view, values, trend in (("Prices", prices[name], "c" if name == "VIX" else "ct"),
                                   ("Returns", series, "c")):
            test = adfuller(values, regression=trend, autolag="AIC")
            adf[view][name] = {
                "ADF statistic": test[0], "5% critical value": test[4]["5%"],
                "p-value": test[1],
                "Result": "Stationary" if test[1] < 0.05 else "Not stationary"}
    return (pd.DataFrame(summary).T,
            {view: pd.DataFrame(rows).T for view, rows in adf.items()})


@st.cache_data(show_spinner="Fitting the models on the estimation window...")
def fit_models(horizon, n_eval):
    """Fit all three models on the estimation window only, using quant.py."""
    _, train, _ = race.samples(horizon, n_eval)

    ols = quant.fit_ols(train)
    lags = int(4 * (len(train) / 100) ** (2 / 9))         # Newey-West rule of thumb
    hac = ols.get_robustcov_results("HAC", maxlags=lags)
    ols_table = pd.DataFrame(
        {"Estimate": hac.params, "HAC SE": hac.bse,
         "t-stat": hac.tvalues, "p-value": hac.pvalues},
        index=["Constant"] + [f"{name}, lagged" for name in REGRESSORS])

    low_high = hac.conf_int()[1:]
    ols_effects = pd.DataFrame({"Estimate": hac.params[1:], "Low": low_high[:, 0],
                                "High": low_high[:, 1]}, index=REGRESSORS)

    order, arima_table = quant.select_arima(train)
    arima = quant.fit_arima(train, order)

    garch_name, garch_table = quant.select_garch(train, SCALE)
    garch = quant.fit_garch(train, garch_name, SCALE)
    # Undo the scaling so that the parameters read in % like everything else
    undo = pd.Series({"mu": SCALE, "omega": SCALE ** 2}).reindex(garch.params.index).fillna(1)
    garch_params = pd.DataFrame({
        "Estimate": garch.params / undo, "Std error": garch.std_err / undo,
        "t-stat": garch.tvalues, "p-value": garch.pvalues})

    arch_test = het_arch(train[TARGET] - train[TARGET].mean(), nlags=10)
    tests = pd.concat({
        "OLS": quant.diagnostics(ols.resid),
        "ARIMA": quant.diagnostics(arima.resid[arima.loglikelihood_burn:],
                                   model_df=order[0] + order[2]),
        "GARCH": quant.diagnostics(garch.std_resid)})
    burn = arima.loglikelihood_burn
    errors = {"OLS": ols.resid, "GARCH": garch.std_resid,
              "ARIMA": pd.Series(arima.resid[burn:], index=train.index[burn:])}
    return {
        "errors": errors, "ols_fitted": ols.fittedvalues, "ols_effects": ols_effects,
        "nu": garch.params.get("nu"),            # only if the errors are Student-t
        "train": train, "ols_table": ols_table, "r2": ols.rsquared,
        "order": order, "arima_table": arima_table,
        "garch_name": garch_name, "garch_table": garch_table, "garch_params": garch_params,
        "persistence": garch.params["alpha[1]"] + garch.params["beta[1]"],
        "volatility": garch.conditional_volatility / SCALE,
        "arch_p": arch_test[1], "tests": tests}


NAIVE_DAYS = 20         # the volatility benchmark quoted in "What we learned"
SPLIT_DAYS = 500        # "What we learned" compares evaluation windows below and from here


@st.cache_data(show_spinner="Scoring every saved race...")
def scored_runs(stamp):
    """race.sweep with the default naive forecasts. stamp: race.saved_runs_stamp(),
    so the scores are worked out again whenever a saved run changes."""
    return race.sweep("zero", NAIVE_DAYS)


def and_list(items):
    items = [str(x) for x in items]
    return " and ".join(items) if len(items) < 3 else ", ".join(items[:-1]) + " and " + items[-1]


def learned_numbers(fit):
    """The numbers quoted in the "What we learned" panel. Each key is a placeholder
    in dashboard_text.md: {garch_lead_min} there shows the value of "garch_lead_min".
    The race numbers cover every saved run; fit (the Models tab's estimates) gives
    the rest."""
    runs = scored_runs(race.saved_runs_stamp())
    if runs.empty:
        return {}
    ret, vol = runs[runs["race"] == "return"], runs[runs["race"] == "volatility"]
    significant = runs["p"] < race.SIGNIFICANCE
    losses = ret[(ret["p"] < race.SIGNIFICANCE) & (ret["ratio"] > 1)]
    vol_lead = (1 - vol["ratio"]) * 100
    base = vol[vol["days"] == race.BASE_EVAL]
    short, long = vol[vol["days"] < SPLIT_DAYS], vol[vol["days"] >= SPLIT_DAYS]
    misses = long[long["p"] >= race.SIGNIFICANCE]

    def p_range(rows, end):
        return p_cell(rows["p"].min() if end == "min" else rows["p"].max()) if len(rows) else "–"

    def day_span(days):
        low, high = min(days, default=0), max(days, default=0)
        return "–" if not len(days) else f"{low:,}" if low == high else f"{low:,} to {high:,}"

    numbers = {
        "runs": len(vol),
        "return_tests": len(ret),
        "return_wins": int((significant & (runs["ratio"] < 1))[ret.index].sum()),
        "return_best_lead": f"{(1 - ret['ratio'].min()) * 100:.2f}%",
        "return_losses": len(losses),
        "loss_models": and_list(losses["model"].unique()) or "no model",
        "loss_days": day_span(losses["days"].unique()),
        "loss_windows": and_list(sorted(losses["window"].unique())) or "–",
        "naive_days": NAIVE_DAYS,
        "garch_ahead": int((vol["ratio"] < 1).sum()),
        "garch_lead_min": f"{vol_lead.min():.1f}%",
        "garch_lead_max": f"{vol_lead.max():.1f}%",
        "base_days": race.BASE_EVAL,
        "base_runs": len(base),
        "base_sig": int(significant[base.index].sum()),
        "base_p_min": p_range(base, "min"), "base_p_max": p_range(base, "max"),
        "split_days": SPLIT_DAYS,
        "short_runs": len(short),
        "short_sig": int(significant[short.index].sum()),
        "long_runs": len(long),
        "long_sig": int(significant[long.index].sum()),
        "long_p_min": p_range(long, "min"), "long_p_max": p_range(long, "max"),
        # e.g. "all 4 settings at 850 days" or "2 of 4 settings at 900 days": where
        # GARCH's lead is not significant from SPLIT_DAYS up
        "long_misses": and_list(
            f"{'all' if len(rows) == total else f'{len(rows)} of'} {total} settings at {days:,} days"
            for days, rows in misses.groupby("days")
            for total in [(long["days"] == days).sum()]) or "none",
    }
    if fit is not None:
        arch = fit["tests"].xs("ARCH", level=1)["p-value"]
        numbers |= {"ols_r2": f"{fit['r2']:.1%}", "ols_arch_p": p_text(arch["OLS"]),
                    "arima_arch_p": p_text(arch["ARIMA"]), "garch_arch_p": p_text(arch["GARCH"])}
        # The S&P 500 links in the Models tab's "Does knowing the past help?" chart
        train, market = fit["train"], "S&P 500"
        lagged = quant.VARIABLES[REGRESSORS.index(market)]
        numbers |= {"sp_same_day": signed(train[TARGET].corr(train[market])),
                    "sp_lagged": signed(train[TARGET].corr(train[lagged])),
                    "lag_when": "the day before" if h == 1 else f"{h} days earlier"}
    return numbers


def signed(x):
    """A correlation with its sign, and a true minus sign: +0.48, −0.02."""
    return f"{x:+.2f}".replace("-", "−")


def expected_vs_estimated(fit):
    """Our theory for each OLS regressor against the estimate. The expected effects
    are the table in the "ols_expected" panel of dashboard_text.md; an expected
    effect that starts with + or − is checked against the estimate's sign."""
    cells = [line.strip().strip("|").split("|")
             for line in read_panel("ols_expected").splitlines() if line.strip().startswith("|")]
    expected = {row[0].strip(): row[1].strip() for row in cells[2:] if len(row) > 1}  # skip the header
    when = "yesterday" if h == 1 else f"{h} days earlier"
    rows = {}
    for name in REGRESSORS:
        estimate, p = fit["ols_table"].loc[f"{name}, lagged", ["Estimate", "p-value"]]
        theory = expected.get(name, "–")
        sign = {"+": 1, "−": -1, "-": -1}.get(theory[:1])
        rows[f"{name} ({when})"] = {
            "Expected effect": theory,
            "Estimated effect": signed(estimate),
            "Significant?": f"{'Yes' if p < 0.05 else 'No'} ({p_text(p)})",
            "Sign as expected?": "–" if sign is None else "Yes" if sign * estimate > 0 else "No"}
    frame = pd.DataFrame(rows).T
    frame.index.name = "Regressor"
    return frame


# --------------------------------------------------------------------------
# 3. Small display helpers
# --------------------------------------------------------------------------
def card(title, figure, key, note=None):
    """A chart in a bordered box with a title and an optional reading note.
    figure: a Plotly chart, or the animated race as HTML."""
    with st.container(border=True, key=f"card_{key}"):
        st.markdown(f"**{title}**")
        if note:
            st.caption(note)
        if isinstance(figure, str):
            st.iframe(figure, height=530)          # room for the skip button under the race
        else:
            st.plotly_chart(charts.on_dark(figure) if f1 else figure, theme=None,
                            width="stretch", key=key, config={"displayModeBar": False})


def read_panel(name):
    """One panel of dashboard_text.md: the text after its '<!-- panel: name -->'
    marker, up to the next marker. Read on every run, so an edit shows as soon
    as the page is refreshed."""
    parts = re.split(r"<!--\s*panel:\s*(\w+)\s*-->", TEXT_FILE.read_text(encoding="utf-8"))
    panels = dict(zip(parts[1::2], (text.strip() for text in parts[2::2])))
    return panels.get(name, f"*No panel called `{name}` in {TEXT_FILE.name}.*")


def text_panel(name, numbers=None):
    """One panel of dashboard_text.md, folded up until it is clicked. The panel's
    first line, its "### heading", is the label that stays visible.
    numbers: {placeholder: value}. Each {placeholder} in the text is replaced by
    its value; an unknown one is left as it is, so a typo shows on the page."""
    text = read_panel(name)
    numbers = numbers or {}
    text = re.sub(r"\{(\w+)\}", lambda m: str(numbers.get(m[1], m[0])), text)
    # Streamlit reads text between two $ signs as a formula: "$47 ... $308" would turn
    # into maths. The panels hold prices, not formulas, so every $ is a dollar sign.
    text = text.replace("$", r"\$")
    heading, _, body = text.partition("\n")
    with st.expander(f"**{heading.lstrip('# ')}**"):
        st.markdown(body)


def table(frame, formats=None, highlight=None, **kwargs):
    """A table of numbers. highlight: index label of one row to pick out."""
    st.html(formula_one.data_table(frame, formats, highlight, **kwargs))


def day(date):
    return f"{date.day} {date:%b %Y}"


def p_text(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def p_cell(p):
    return "–" if pd.isna(p) else "< 0.001" if p < 0.001 else f"{p:.3f}"


def two_decimals(x):
    return f"{x:.2f}".replace("-0.00", "0.00")


def lead(board, loss):
    """How far each model is ahead of the naive forecast, in %."""
    return (1 - board[f"{loss} ratio"].drop("Naive").astype(float)) * 100


def scoreboard(board, ratio_column, losses):
    """Scoreboard table, with a plain-language result for each model."""
    shown = board.copy()
    shown.index.name = "Model"
    shown["Result"] = [race.outcome(ratio, p) for ratio, p
                       in zip(board[ratio_column], board["DM p-value"])]
    # The benchmark has no test against itself, so these two columns become text
    shown["DM stat"] = ["–" if pd.isna(x) else f"{x:+.2f}" for x in board["DM stat"]]
    shown["DM p-value"] = [p_cell(p) for p in board["DM p-value"]]
    formats = dict.fromkeys(losses, "{:.3f}") | {f"{x} ratio": "{:.4f}" for x in losses}
    if f1:
        shown = shown.sort_values(ratio_column)           # best model in pole position
        for column, style in formats.items():
            shown[column] = shown[column].map(style.format)
        st.html(formula_one.tower(shown, charts.DARK_COLORS))
    else:
        table(shown, formats)
    st.caption("A ratio below 1 beats the naive forecast. A negative DM statistic means a smaller "
               "average loss, and a p-value below 0.05 means the gap is statistically significant.")


def compare(settings):
    """Leads and DM p-values for several saved runs.
    settings: {column name: (horizon, evaluation days, window scheme)}"""
    leads, pvalues = {}, {}
    for column, (horizon, days, scheme) in settings.items():
        run = race.load_saved(horizon, days, scheme)
        if run is None:
            continue
        _, _, m = race.mean_race(run, horizon, mean_bench)
        _, _, v = race.volatility_race(run, horizon, var_days)
        leads[column] = {f"{k} (return)": x for k, x in lead(m, "RMSE").items()}
        leads[column]["GARCH (volatility)"] = lead(v, "QLIKE")["GARCH"]
        pvalues[column] = {f"{k} (return)": p for k, p in m["DM p-value"].drop("Naive").items()}
        pvalues[column]["GARCH (volatility)"] = v.loc["GARCH", "DM p-value"]
    return pd.DataFrame(leads), pd.DataFrame(pvalues)


def count_significant(pvalues):
    hits = int((pvalues < race.SIGNIFICANCE).sum().sum())
    subject = "None" if hits == 0 else f"{hits}"
    return (f"{subject} of these {pvalues.size} results {'is' if hits < 2 else 'are'} "
            "statistically significant (p below 0.05).")


def error_graphs(model, fit):
    """The graphs behind the diagnostics table: one per test, plus two overviews."""
    errors, color = fit["errors"][model], charts.MODEL_COLORS[model]
    tests = fit["tests"].loc[model]["p-value"]
    label = "Standardised error" if model == "GARCH" else "Error (%)"
    dist, dist_name, curve_name = None, "normal", "Normal curve"
    if model == "GARCH" and fit["nu"] is not None:         # the model assumes a Student-t
        nu = fit["nu"]
        dist = stats.t(nu, scale=np.sqrt((nu - 2) / nu))
        dist_name, curve_name = "Student-t", "Student-t curve"

    left, right = st.columns([3, 2])
    with left:
        card(f"{model} errors over time", charts.errors_over_time(errors, label, color),
             f"{model}_errors")
    with right:
        card(f"{model} errors: distribution",
             charts.histogram(errors, label, color, dist.pdf if dist else None, curve_name),
             f"{model}_hist")
    left, middle, right = st.columns(3)
    with left:
        card("Autocorrelation of errors", charts.autocorrelation(errors, color=color),
             f"{model}_acf", f"Ljung-Box test: {p_text(tests['Ljung-Box'])}.")
    with middle:
        card("Autocorrelation of squared errors",
             charts.autocorrelation(errors ** 2, color=color), f"{model}_acf2",
             f"ARCH test: {p_text(tests['ARCH'])}.")
    with right:
        card("Q-Q plot", charts.qq_plot(errors, color, dist, dist_name), f"{model}_qq",
             "Against the assumed Student-t." if dist else
             f"Jarque-Bera test: {p_text(tests['Jarque-Bera'])}.")


def needs_run():
    st.info("Choose **Run this race** at the top of the page to see these results.")


# --------------------------------------------------------------------------
# 4. Controls (brief 2.3: evaluation window and horizon must be adjustable)
# --------------------------------------------------------------------------
prices, returns, dropped_days = load_data()

longest = len(returns) - 2 * max(race.HORIZONS) - race.ESTIMATION_DAYS
if longest < race.BASE_EVAL:
    st.error(f"Only {len(returns)} observations, which is too few for an estimation window of "
             f"{race.ESTIMATION_DAYS} days and an evaluation window of {race.BASE_EVAL}.")
    st.stop()

# The theme switch, which formula_one.css fixes to the top right of the page
with st.container(key="f1_switch"):
    f1 = st.toggle("🏎️ Formula 1 theme", value=True, key="f1_on")
st.html(formula_one.css(f1))

with st.sidebar:
    st.header("Race settings")
    n_eval = st.slider(
        "Evaluation window (trading days)", race.BASE_EVAL,
        max(race.BASE_EVAL + 50, min(race.EVAL_OPTIONS[-1], longest // 50 * 50)),
        race.BASE_EVAL, step=50,
        help="The last N days are used only to score forecasts.")
    h = st.radio("Forecast horizon", race.HORIZONS,
                 format_func=lambda d: "1 day ahead" if d == 1 else f"{d} days ahead",
                 help="5 days ahead means the one-day return on the fifth trading day from now, "
                      "not the total return over the week.")
    window = st.radio(
        "Estimation window", race.WINDOWS, format_func=str.capitalize,
        help="Models are re-estimated before every forecast. Rolling always uses the latest "
             "750 days; expanding starts at 750 and keeps every day added since.")
    st.subheader("Naive benchmarks")
    mean_bench = st.selectbox(
        "Return forecast", ["zero", "mean"],
        format_func={"zero": "Zero return", "mean": "Average past return"}.get)
    var_days = int(st.slider("Volatility: average of the last (days)", 5, 250, 20))

if n_eval > longest:
    st.error("That evaluation window is too long for the data. Choose a shorter one.")
    st.stop()

_, train, test = race.samples(h, n_eval)
horizon_text = "tomorrow" if h == 1 else f"{h} days ahead"

# --------------------------------------------------------------------------
# 5. Header, and the forecasts for these settings
# --------------------------------------------------------------------------
# The title and the tabs stay on screen while the page scrolls (see formula_one.css)
with st.container(key="frozen_title"):
    st.title("🏎️ The Forecasting Grand Prix", anchor=False)
    if f1:
        st.html('<div class="chequer"></div>')
st.html(formula_one.TAB_TO_TOP, unsafe_allow_javascript=True)
st.markdown(f"Can econometric models forecast **{TARGET}**, the lithium producer, better than "
            "a naive guess? OLS, ARIMA and GARCH compete on days they have never seen.")

frame = race.load_saved(h, n_eval, window)
if frame is None:
    minutes = max(1, round(n_eval * 0.2 / 60))
    st.warning(f"These settings haven't been run yet. Re-estimating the models for {n_eval} "
               f"days takes about {minutes} to {2 * minutes + 1} minutes, and is then saved.")
    if st.button("Run this race", type="primary"):
        try:
            with st.spinner("Running the race. Keep this page open..."):
                race.run_forecasts(h, n_eval, window)
        except (RuntimeError, ValueError, AssertionError) as error:
            st.error(f"A model could not be estimated with these settings: {error}. "
                     "Try another evaluation window.")
        else:
            st.rerun()
else:
    actual, mean_fc, mean_board = race.mean_race(frame, h, mean_bench)
    realised, vol_fc, vol_board = race.volatility_race(frame, h, var_days)
    mean_headline, mean_detail = race.verdict(mean_board, "RMSE")
    vol_headline, vol_detail = race.verdict(vol_board, "QLIKE")

tab_overview, tab_data, tab_models, tab_results, tab_mean, tab_vol = st.tabs(
    ["Overview", "Data", "Models", "Results", "Return race", "Volatility race"])

# --------------------------------------------------------------------------
# 6. Overview: why we chose Albemarle, and our conclusions
# --------------------------------------------------------------------------
with tab_overview:
    text_panel("why_albemarle")

    # The numbers in our conclusions are worked out from the saved runs
    try:
        first_fit = fit_models(h, n_eval)         # the same estimates as the Models tab
    except (RuntimeError, ValueError):
        first_fit = None
    learned = learned_numbers(first_fit)
    if learned:
        text_panel("what_we_learned", learned)
    else:                                         # no race has been saved yet
        needs_run()

# --------------------------------------------------------------------------
# 7. Results
# --------------------------------------------------------------------------
with tab_results:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Days to learn from", f"{len(train)}", border=True,
              help=f"First estimation window: {day(train.index[0])} to {day(train.index[-1])}")
    c2.metric("Days to forecast", f"{len(test)}", border=True,
              help=f"{day(test.index[0])} to {day(test.index[-1])}")
    c3.metric("Horizon", "1 day" if h == 1 else f"{h} days", border=True)
    c4.metric("Estimation window", window.capitalize(), border=True)

    if frame is None:
        needs_run()
    else:
        left, right = st.columns(2)
        with left:
            st.subheader("Return race")
            st.markdown(f"**{mean_headline}.** {mean_detail}")
        with right:
            st.subheader("Volatility race")
            st.markdown(f"**{vol_headline}.** {vol_detail}")
        left, right = st.columns(2)             # a new row, so the cards line up
        with left:
            card("Lead over the naive forecast, by RMSE",
                 charts.standings(lead(mean_board, "RMSE"), charts.MODEL_COLORS),
                 "standings_mean")
        with right:
            vol_leads = pd.Series({f"GARCH, {loss}": lead(vol_board, loss)["GARCH"]
                                   for loss in ("QLIKE", "RMSE")})
            card("Lead over the naive forecast, by each loss",
                 charts.standings(vol_leads, dict.fromkeys(vol_leads.index,
                                                           charts.MODEL_COLORS["GARCH"])),
                 "standings_vol")

        # The same race under other settings
        explain = ("Lead over the naive forecast: green is ahead, red is behind. Returns are "
                   "scored by RMSE and volatility by QLIKE, and p is the Diebold-Mariano p-value. ")
        grid, grid_p = compare({
            f"{days} day{'s' if days > 1 else ''}, {scheme}": (days, n_eval, scheme)
            for days in race.HORIZONS for scheme in race.WINDOWS})
        card("Do the horizon and estimation window matter?", charts.settings_grid(grid, grid_p),
             "grid_settings", explain + count_significant(grid_p))

        lengths = sorted({*race.COMPARE_EVALS, n_eval})
        grid, grid_p = compare({f"Last {days} days": (h, days, window) for days in lengths})
        card("Does the evaluation window matter?", charts.settings_grid(grid, grid_p),
             "grid_lengths", "More days to score make a real difference easier to detect. "
             + count_significant(grid_p))

# --------------------------------------------------------------------------
# 8. Data
# --------------------------------------------------------------------------
with tab_data:
    st.subheader("What we are forecasting")
    st.markdown(f"Daily data from **{day(prices.index[0])}** to **{day(prices.index[-1])}** "
                f"({len(returns):,} daily changes), from Yahoo Finance. We forecast "
                f"{TARGET}; the other three series are used to try to predict it.")
    view = st.radio("Show", ["Prices", "Daily changes"], horizontal=True,
                    label_visibility="collapsed")
    showing_prices = view == "Prices"
    card(view, charts.series_panels(prices if showing_prices else returns,
                                    PRICE_UNITS if showing_prices else UNITS, test.index[0]),
         "series_panels", "The shaded area is the evaluation window set in the sidebar.")

    card(f"Total return since {day(prices.index[0])}",
         charts.total_returns(prices.drop(columns="VIX")), "total_returns",
         "How much each has gained or lost in total, with dividends reinvested for Albemarle and "
         "the S&P 500. VIX is left out because it can't be bought and held.")

    summary, stationarity = describe_data(prices, returns)
    chosen = st.selectbox("Series to show in the distribution chart", list(returns.columns))
    kurtosis = summary.loc[f"{chosen} ({UNITS[chosen]})", "Kurtosis"]
    jb_p = summary.loc[f"{chosen} ({UNITS[chosen]})", "JB p-value"]
    left, right = st.columns(2)
    with left:
        card(f"Distribution of daily changes: {chosen}",
             charts.histogram(returns[chosen], f"Daily change ({UNITS[chosen]})",
                              charts.SERIES_COLORS[chosen]), "histogram",
             f"Kurtosis is {kurtosis:.1f}, against 3 for a normal curve. Jarque-Bera test of "
             f"normality: {p_text(jb_p)}.")
    with right:
        card("Same-day correlation between daily changes",
             charts.correlation_heatmap(returns.corr()), "correlation",
             "A forecast can only use earlier days. The Models tab shows how little of this "
             "survives.")

    st.subheader("Big moves cluster together")
    st.markdown("Past returns say little about tomorrow's **return** (left). Past **squared** "
                "returns do help predict how large the next move will be (right), so volatility "
                "should be easier to forecast.")
    left, right = st.columns(2)
    band_note = "Full sample. Bars inside the grey band can't be told apart from noise."
    with left:
        card("Autocorrelation of Albemarle's returns",
             charts.autocorrelation(returns[TARGET]), "acf_data", band_note)
    with right:
        card("Autocorrelation of Albemarle's squared returns",
             charts.autocorrelation(returns[TARGET] ** 2), "acf2_data", band_note)

    st.subheader("Descriptive statistics")
    table(summary, {"JB p-value": p_cell, "Jarque-Bera": "{:,.0f}",
                    **dict.fromkeys(["Mean", "Std dev", "Min", "Max", "Skewness", "Kurtosis"],
                                    two_decimals)})
    st.subheader("Stationarity (ADF test)")
    st.markdown("The models need a series whose behaviour is stable over time. A p-value below "
                "0.05 rejects a unit root, so the series counts as stationary. We model daily "
                "changes instead of prices for this reason.")
    adf_view = st.radio("Show the test for", ["Prices", "Returns"], horizontal=True)
    table(stationarity[adf_view], {"ADF statistic": "{:.2f}", "5% critical value": "{:.2f}",
                                   "p-value": p_cell})
    st.caption("S&P 500 is measured by the SPY fund."
               + (f" {dropped_days} days on which at least one market had no price were removed, "
                  "so the next day's change spans the gap." if dropped_days else ""))

# --------------------------------------------------------------------------
# 9. Models
# --------------------------------------------------------------------------
with tab_models:
    st.markdown(f"The models as first estimated, on the {len(train)} days from "
                f"**{day(train.index[0])}** to **{day(train.index[-1])}**. No evaluation day is "
                "used to choose them.")
    try:
        fit = fit_models(h, n_eval)
    except (RuntimeError, ValueError) as error:
        fit = None
        st.error(f"The models could not be estimated on this window: {error}")

    if fit is not None:
        # ---- OLS
        st.header("OLS", divider="gray")
        left, right = st.columns(2)
        with left:
            # One predictor per line, so that it fits the column without a scroll bar
            st.latex(rf"\begin{{aligned}} r_t = \beta_0 &+ \beta_1\,\mathrm{{S\&P500}}_{{t-{h}}} \\ "
                     rf"&+ \beta_2\,\mathrm{{Copper}}_{{t-{h}}} \\ "
                     rf"&+ \beta_3\,\Delta\mathrm{{VIX}}_{{t-{h}}} + \varepsilon_t \end{{aligned}}")
            st.markdown("- **S&P 500:** Albemarle rises and falls with the whole market.\n"
                        "- **Copper:** tracks the industrial and electrification demand that "
                        "also drives lithium.\n"
                        "- **VIX:** when fear rises, investors sell risky shares first.")
            table(fit["ols_table"], "{:.3f}".format)
            useful = int((fit["ols_table"]["p-value"].iloc[1:] < 0.05).sum())
            st.markdown(f"These explain **{fit['r2']:.1%}** of the variation in returns, and "
                        + ("none of them is" if useful == 0 else
                           f"{useful} of them {'is' if useful == 1 else 'are'}")
                        + " statistically significant.")
            st.caption("HAC SE: standard errors robust to changing volatility and "
                       "autocorrelation (Newey-West).")
        with right:
            estimation = fit["train"]
            same_day = {c: estimation[TARGET].corr(estimation[c]) for c in REGRESSORS}
            lagged = {c: estimation[TARGET].corr(estimation[v])
                      for c, v in zip(REGRESSORS, quant.VARIABLES)}
            ago = "Previous day" if h == 1 else f"{h} days earlier"
            card("Does knowing the past help?",
                 charts.lag_correlation(pd.DataFrame({"Same day": same_day, ago: lagged})),
                 "lag_corr", "Same-day links can't be used in a forecast, because those numbers "
                             "aren't known yet. Only the lagged links can.")

        left, right = st.columns(2)
        with left:
            card("How much does each variable matter?", charts.coefficients(fit["ols_effects"]),
                 "ols_effects", "Estimates with 95% confidence intervals. One that crosses zero "
                                "is not significant.")
        with right:
            card("Fitted against actual returns",
                 charts.fitted_vs_actual(fit["ols_fitted"], estimation[TARGET]), "ols_fit",
                 "Note the scales: the fitted returns barely move compared with the actual ones.")
        error_graphs("OLS", fit)

        # Our theory against the estimates. The expected effects are in dashboard_text.md.
        with st.container(border=True, key="card_ols_expected"):
            st.markdown("**What we expected, and what we found**")
            table(expected_vs_estimated(fit))

        # ---- ARIMA
        st.header("ARIMA", divider="gray")
        left, middle, right = st.columns(3)
        with left:
            chosen_order = f"ARIMA{fit['order']}"
            arima_table = fit["arima_table"].copy()
            arima_table["Order"] = [f"ARIMA{o}" for o in arima_table["Order"]]
            arima_table = arima_table.set_index("Order")
            table(arima_table, "{:,.1f}".format, highlight=chosen_order)
            text = f"The lowest BIC picks **{chosen_order}**."
            if arima_table["AIC"].idxmin() != chosen_order:
                text += (f" AIC would pick {arima_table['AIC'].idxmin()}, but BIC penalises "
                         "extra parameters more.")
            if tuple(fit["order"]) == (0, 0, 0):
                text += (" With no AR or MA terms, the forecast is simply the **average past "
                         "return**: the model finds no pattern worth using.")
            st.markdown(text)
        with middle:
            card("Autocorrelation (ACF)",
                 charts.autocorrelation(fit["train"][TARGET]), "acf")
        with right:
            card("Partial autocorrelation (PACF)",
                 charts.autocorrelation(fit["train"][TARGET], partial=True), "pacf")

        card("Comparing the candidate models", charts.information_criteria(
            arima_table, charts.MODEL_COLORS["ARIMA"]), "arima_ic")
        error_graphs("ARIMA", fit)

        # ---- GARCH
        st.header("GARCH", divider="gray")
        left, right = st.columns([2, 3])
        with left:
            st.markdown("The ARCH-LM test " + ("finds" if fit["arch_p"] < 0.05 else "finds no")
                        + f" volatility clustering to model ({p_text(fit['arch_p'])}). The "
                        f"lowest BIC picks **{fit['garch_name']}**.")
            table(fit["garch_table"].set_index("Model"), "{:,.1f}".format,
                  highlight=fit["garch_name"])
            table(fit["garch_params"], {"Estimate": "{:.3f}", "Std error": "{:.3f}",
                                        "t-stat": "{:.2f}", "p-value": p_cell})
        with right:
            card("Volatility estimated by GARCH",
                 charts.conditional_volatility(fit["train"][TARGET], fit["volatility"]),
                 "garch_vol", f"Persistence (α + β) is {fit['persistence']:.2f}. The closer to "
                              "1, the longer a shock to volatility lasts.")

        left, right = st.columns(2)
        with left:
            card("Comparing the candidate models", charts.information_criteria(
                fit["garch_table"].set_index("Model"), charts.MODEL_COLORS["GARCH"]), "garch_ic")
        with right:
            card("Why GARCH? Autocorrelation of squared returns", charts.autocorrelation(
                fit["train"][TARGET] ** 2, color=charts.MODEL_COLORS["GARCH"]), "garch_acf2")
        error_graphs("GARCH", fit)

        # ---- Diagnostics
        st.header("Diagnostics", divider="gray")
        st.markdown("Tests on what each model leaves unexplained. A p-value **above 0.05** means "
                    "the test finds no problem.")
        meaning = {"Ljung-Box": "No pattern left in the errors",
                   "ARCH": "No volatility clustering left in the errors",
                   "Jarque-Bera": "Errors follow a normal curve"}
        rows = fit["tests"].reset_index(names=["Model", "Test"])
        rows.insert(2, "What it checks", rows["Test"].map(meaning))
        rows["Result"] = np.where(rows["p-value"] >= 0.05, "✅ No problem found", "⚠️ Fails")
        table(rows, {"Statistic": "{:.1f}", "p-value": p_cell}, hide_index=True)
        ols_arch = fit["tests"].loc[("OLS", "ARCH"), "p-value"]
        garch_arch = fit["tests"].loc[("GARCH", "ARCH"), "p-value"]
        if ols_arch < 0.05 <= garch_arch:
            st.markdown("OLS and ARIMA leave volatility clustering in their errors. GARCH "
                        "removes it, which is its job.")

# --------------------------------------------------------------------------
# 10. The two races
# --------------------------------------------------------------------------
with tab_mean:
    if frame is None:
        needs_run()
    else:
        st.subheader(f"Who best forecasts the return for {horizon_text}?")

        # 1. The race first
        naive_errors = ev.squared_errors(actual, mean_fc["Naive"])
        curves = {name: pd.Series(ev.cumulative_loss_differential(
                      ev.squared_errors(actual, series), naive_errors), index=actual.index)
                  for name, series in mean_fc.items() if name != "Naive"}
        colors = charts.DARK_COLORS if f1 else charts.MODEL_COLORS
        # A new key for each set of settings, so that a new race hides its results again
        results_key = f"results_mean_{h}_{n_eval}_{window}_{mean_bench}"
        card("Who is winning as time goes by?",
             formula_one.race_page(curves, colors, f1, mean_headline, 20, results_key),
             "mean_lead",
             "Graph: running total of the naive forecast's squared error minus the model's. A "
             "rising line is gaining on the naive forecast; a falling line is losing to it. "
             "Track: the same race, with the cars in the same order.")
        if frame["ARIMA_Order"].iloc[0] == "(0, 0, 0)":
            st.caption("ARIMA(0, 0, 0) and the GARCH mean both forecast a constant average "
                       "return, so they run close together.")

        # 2. Then the results, hidden by the race until it is run or skipped
        with st.container(key=results_key):
            st.markdown(f"**{mean_headline}.** {mean_detail}")
            scoreboard(mean_board, "RMSE ratio", ["RMSE", "MAE"])

            dm, p = race.ols_vs_arima(actual, mean_fc, h)
            if np.isnan(p):
                st.markdown("**OLS against ARIMA:** the two forecasts are identical.")
            else:
                st.markdown(
                    f"**OLS against ARIMA:** {'OLS' if dm < 0 else 'ARIMA'} has the smaller "
                    f"errors, {'and' if p < 0.05 else 'but'} the difference is "
                    f"{'' if p < 0.05 else 'not '}significant (DM = {dm:+.2f}, p = {p:.2f}).")

        card("Forecasts against what happened",
             events.add_events(charts.forecasts_vs_actual(actual, mean_fc),
                               actual.index.min(), actual.index.max()), "mean_fc",
             f"Daily returns have a standard deviation of {actual.std():.1f}%, while the "
             "forecasts stay close to zero. Almost all of the movement is unpredictable.")

with tab_vol:
    if frame is None:
        needs_run()
    else:
        st.subheader(f"Who best forecasts the volatility for {horizon_text}?")

        # 1. The race first
        curve = pd.Series(ev.cumulative_loss_differential(
            ev.qlike_series(realised, vol_fc["GARCH"]),
            ev.qlike_series(realised, vol_fc["Naive"])), index=realised.index)
        colors = charts.DARK_COLORS if f1 else charts.MODEL_COLORS
        results_key = f"results_vol_{h}_{n_eval}_{window}_{var_days}"
        card("Who is winning as time goes by?",
             formula_one.race_page({"GARCH": curve}, colors, f1, vol_headline, 8, results_key),
             "vol_lead",
             "Graph: running total of the naive forecast's QLIKE minus GARCH's. A rising line "
             "means GARCH is gaining on the naive forecast. Track: the same race, with the cars "
             "in the same order.")

        # 2. Then the results, hidden by the race until it is run or skipped
        with st.container(key=results_key):
            st.markdown(f"**{vol_headline}.** {vol_detail}")
            scoreboard(vol_board, "QLIKE ratio", ["RMSE", "QLIKE"])
        card("Forecasts against what happened",
             events.add_events(charts.volatility_vs_actual(realised, vol_fc),
                               realised.index.min(), realised.index.max()), "vol_fc",
             f"Naive is based on the last {var_days} days. One day's move is a very noisy "
             "measure of true volatility, so no forecast can follow every bar.")
